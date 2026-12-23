#!/usr/bin/env python
"""UQ without a second model: predict the surrogate's error from theta.

The reference waveform is a fixed function of theta and so is the surrogate, so
the mismatch E(theta) is a fixed function too. Its largest part is systematic
(the paper: noise-sample spread explains ~10% of it). A systematic error that
varies smoothly over parameter space can be LEARNED from a modest number of
waveforms where the truth is known, and then predicted everywhere else.

  1. calibration rows: theta and the measured mismatch (truth needed);
  2. predictor: k-nearest-neighbour average of log10(mismatch) in theta;
  3. split conformal: on calibration rows not used for the fit, take the
     (1 - alpha) quantile of (actual - predicted); adding it to the prediction
     gives an upper bound that holds for a NEW theta with probability
     >= 1 - alpha (distribution-free, for theta drawn like the calibration set);
  4. test rows: never used above; check ranking, coverage and tightness.

Input: any CSV of the frozen-protocol evaluation (fig_context_fraction.py eval),
e.g. the 5000-waveform headline CSV. No GPU, no model, seconds.

    python scripts/error_map_calibration.py --csv results/headline_K12_M1.csv \\
        --n-cal 1000 --out results/error_map.csv

The CSV stays at --out. The figure is written as PDF and PNG to paper_figs/out/,
named after the CSV stem unless --fig-out is given.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "paper_figs"))
from style import apply_style, save  # noqa: E402


def features(d: pd.DataFrame) -> np.ndarray:
    """theta -> unit box, as in models.surrogate.normalize_theta."""
    return np.column_stack([2 * (d.q - 1) / 7 - 1, d.chi1z / 0.8, d.chi2z / 0.8])


def knn_predict(x_fit, y_fit, x_new, k):
    k = min(k, len(x_fit))
    dist, idx = cKDTree(x_fit).query(x_new, k=k)
    dist, idx = dist.reshape(len(x_new), k), idx.reshape(len(x_new), k)
    w = 1.0 / (dist + 1e-3)
    return (w * y_fit[idx]).sum(1) / w.sum(1)


def conformal_fit(x, y, k, alpha, rng):
    """Returns (x_fit, y_fit, q): predictor data and the conformal offset in log10."""
    perm = rng.permutation(len(x))
    n_conf = max(len(x) // 3, 10)
    conf, fit = perm[:n_conf], perm[n_conf:]
    r = y[conf] - knn_predict(x[fit], y[fit], x[conf], k)
    level = min(np.ceil((n_conf + 1) * (1 - alpha)) / n_conf, 1.0)
    return x[fit], y[fit], float(np.quantile(r, level, method="higher"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="evaluation CSV with idx, q, chi1z, chi2z and the mismatch")
    ap.add_argument("--col", default="mm_pt_full")
    ap.add_argument("--n-cal", type=int, default=1000, help="rows idx < n-cal calibrate; the rest test")
    ap.add_argument("--k", type=int, default=12, help="neighbours")
    ap.add_argument("--alpha", type=float, default=0.10, help="1 - coverage of the upper bound")
    ap.add_argument("--target", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/error_map.csv")
    ap.add_argument("--fig-out", default=None,
                    help="figure stem in paper_figs/out/ (default: stem of --out)")
    a = ap.parse_args()

    d = pd.read_csv(a.csv)
    if "context_fraction" in d:
        d = d[d.context_fraction == d.context_fraction.min()]
    d = d.sort_values("idx").reset_index(drop=True)
    cal, test = d[d.idx < a.n_cal], d[d.idx >= a.n_cal]
    if len(cal) < 60 or len(test) < 50:
        raise SystemExit(f"need >= 60 calibration and >= 50 test rows; got {len(cal)} and {len(test)} "
                         f"(the CSV has {len(d)} rows; use an evaluation with more than --n-cal waveforms)")
    xc, yc = features(cal), np.log10(cal[a.col].to_numpy())
    xt, yt = features(test), np.log10(test[a.col].to_numpy())
    rng = np.random.default_rng(a.seed)

    xf, yf, q = conformal_fit(xc, yc, a.k, a.alpha, rng)
    pred = knn_predict(xf, yf, xt, a.k)
    bound = pred + q
    rho = spearmanr(pred, yt).statistic
    cover = float((yt <= bound).mean())
    out = test[["idx", "q", "chi1z", "chi2z"]].copy()
    out["mismatch"] = 10 ** yt; out["predicted"] = 10 ** pred; out["upper_bound"] = 10 ** bound
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); out.to_csv(a.out, index=False)

    print(f"{len(cal)} calibration rows (idx < {a.n_cal}), {len(test)} test rows; k = {a.k}")
    print(f"\nranking:   Spearman rho(predicted, actual) = {rho:.2f}      (noise-sample spread in the paper: 0.08)")
    print(f"accuracy:  rms error of log10(mismatch) = {np.sqrt(np.mean((pred - yt) ** 2)):.2f} dex "
          f"(spread of the actual values: {yt.std():.2f} dex)")
    print(f"bound:     nominal coverage {100 * (1 - a.alpha):.0f}%, measured on the test rows {100 * cover:.1f}%")
    print(f"           bound / actual: median {np.median(10 ** (bound - yt)):.1f}x "
          f"(a constant bound at the same coverage: "
          f"{np.median(10 ** (np.quantile(yc, 1 - a.alpha) - yt)):.1f}x)")
    bad = yt > np.log10(a.target)
    print(f"failures:  {bad.sum()} of {len(test)} test waveforms above {a.target:g}")
    for top in (0.05, 0.10, 0.20):
        flag = pred >= np.quantile(pred, 1 - top)
        print(f"           flag the {int(top * 100):2d}% largest predictions -> catches "
              f"{100 * (flag & bad).sum() / max(bad.sum(), 1):.0f}% of them")
    print("           (noise-sample spread in the paper: 10% -> 31%, 20% -> 50%)")
    ok = bound <= np.log10(a.target)
    print(f"certified: {100 * ok.mean():.0f}% of test waveforms have bound < {a.target:g}; "
          f"of these, {100 * (yt[ok] <= np.log10(a.target)).mean() if ok.any() else float('nan'):.1f}% really are")

    print("\nhow many calibration waveforms are needed?")
    print(f"{'n_cal':>7} {'Spearman':>9} {'coverage':>9} {'bound/actual':>13}")
    for n in (50, 100, 200, 500, 1000, 2000):
        if n > len(cal):
            break
        rs, cs, ts = [], [], []
        for rep in range(20):
            sub = np.random.default_rng(1000 + rep).choice(len(cal), n, replace=False)
            xf2, yf2, q2 = conformal_fit(xc[sub], yc[sub], a.k, a.alpha, np.random.default_rng(rep))
            p2 = knn_predict(xf2, yf2, xt, a.k)
            rs.append(spearmanr(p2, yt).statistic); cs.append((yt <= p2 + q2).mean())
            ts.append(np.median(10 ** (p2 + q2 - yt)))
        print(f"{n:>7} {np.mean(rs):>9.2f} {100 * np.mean(cs):>8.1f}% {np.mean(ts):>12.1f}x")
    print("->", a.out)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        apply_style()
        fig, ax = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        lim = [10 ** min(pred.min(), yt.min()) * 0.7, 10 ** max(bound.max(), yt.max()) * 1.4]
        ax[0].scatter(10 ** pred, 10 ** yt, s=5, alpha=0.4, lw=0)
        ax[0].plot(lim, lim, "k:", lw=1, label="actual = predicted")
        ax[0].plot(lim, np.array(lim) * 10 ** q, "r--", lw=1, label=f"{100 * (1 - a.alpha):.0f}% upper bound")
        ax[0].set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="predicted mismatch (from theta)",
                  ylabel="actual mismatch", title=f"(a) error map: Spearman rho = {rho:.2f}")
        ax[0].legend(frameon=False, fontsize="small")
        order = np.argsort(pred); edges = np.linspace(0, len(order), 11, dtype=int)
        xs = [10 ** np.median(pred[order[edges[i]:edges[i + 1]]]) for i in range(10)]
        y50 = [10 ** np.median(yt[order[edges[i]:edges[i + 1]]]) for i in range(10)]
        y90 = [10 ** np.quantile(yt[order[edges[i]:edges[i + 1]]], 0.9) for i in range(10)]
        ax[1].fill_between(xs, y50, y90, alpha=0.3, lw=0, label="median to p90")
        ax[1].plot(xs, y50, "o-", ms=4, label="median actual")
        ax[1].plot(xs, xs, "k:", lw=1, label="actual = predicted")
        ax[1].set(xscale="log", yscale="log", xlabel="predicted mismatch (10 bins of equal size)",
                  ylabel="actual mismatch", title="(b) reliability")
        ax[1].legend(frameon=False, fontsize="small")
        save(fig, a.fig_out or Path(a.out).stem)
    except Exception as exc:
        print("plot skipped:", exc)


if __name__ == "__main__":
    main()

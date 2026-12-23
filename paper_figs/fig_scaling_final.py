#!/usr/bin/env python
"""Data-scaling figure from ``results/paper/scaling_summary.csv``.

No hard-coded mismatch numbers.  Per-seed medians are faint points.  The solid
curve is the geometric mean over seeds, with a vertical bar from the lowest to
the highest seed median.  The 1M flagship (seed 2) is marked separately.
Power-law fits use every N and, separately, N >= ``--nmin-fit``.

Usage (from repo root)::

    python paper_figs/fig_scaling_final.py \\
        --summary results/paper/scaling_summary_v2.csv --out fm_scaling_82
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PKG = Path(__file__).resolve().parent
_ROOT = _PKG.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_PKG))
from style import C, apply_style, save  # noqa: E402


def fit_powerlaw(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Return (slope, intercept, slope_stderr) of log y = a log x + b."""
    lx, ly = np.log(x), np.log(y)
    a, b = np.polyfit(lx, ly, 1)
    pred = a * lx + b
    n = len(lx)
    if n <= 2:
        return float(a), float(b), float("nan")
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_xx = float(np.sum((lx - lx.mean()) ** 2))
    se = float(np.sqrt(ss_res / (n - 2) / ss_xx)) if ss_xx > 0 else float("nan")
    return float(a), float(b), se


def _n_label(n: float) -> str:
    n = int(n)
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n >= 1000 and n % 1000 == 0:
        return f"{n // 1000}k"
    return str(n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", default="results/paper/scaling_summary.csv")
    ap.add_argument("--target", type=float, default=1e-3)
    ap.add_argument("--floor-col", default="floor_pt_full_median")
    ap.add_argument("--nmin-fit", type=float, default=60_000,
                    help="second power-law fit uses N >= this")
    ap.add_argument("--out", default="fm_scaling_final")
    ap.add_argument("--title", default="")
    ap.add_argument("--flagship-n", type=int, default=1_000_000)
    ap.add_argument("--flagship-seed", type=int, default=2)
    ap.add_argument("--seed-label", default="fine-tune seed")
    ap.add_argument("--mean-label", default="geometric mean, seed range")
    ap.add_argument("--no-floor", action="store_true")
    ap.add_argument("--no-target", action="store_true")
    ap.add_argument("--talk", action="store_true")
    a = ap.parse_args()

    df = pd.read_csv(a.summary)
    per_n = df[df["row_type"] == "per_n"].sort_values("n_train").copy()
    per_s = df[df["row_type"] == "per_seed"].copy()
    if per_n.empty:
        raise SystemExit(f"no per_n rows in {a.summary}")

    apply_style(talk=a.talk)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter

    fig, ax = plt.subplots(figsize=(6.6, 4.8))

    multi_seed = bool((per_n["n_seeds"] > 1).any())
    if multi_seed and not per_s.empty:
        ax.scatter(
            per_s["n_train"], per_s["mm_pt_full_median"],
            s=26, color=C["fm"], alpha=0.35, zorder=2, linewidths=0,
            label=a.seed_label,
        )

    x = per_n["n_train"].to_numpy(float)
    y = per_n["mm_pt_full_median"].to_numpy(float)
    ylo = per_n["mm_pt_full_median_min"].to_numpy(float)
    yhi = per_n["mm_pt_full_median_max"].to_numpy(float)
    # Geometric mean and min/max can differ by roundoff when a size has one seed.
    yerr = np.vstack([np.clip(y - ylo, 0, None), np.clip(yhi - y, 0, None)])
    ax.errorbar(
        x, y, yerr=yerr,
        fmt="o-", color=C["fm"], lw=2.0, ms=7, capsize=3, elinewidth=1.1,
        zorder=3, label=a.mean_label,
    )

    flag = per_s[(per_s["n_train"] == a.flagship_n) & (per_s["seed"] == a.flagship_seed)]
    if len(flag) == 1:
        ax.scatter(
            flag["n_train"], flag["mm_pt_full_median"],
            marker="*", s=160, color=C["accent"], zorder=4,
            label="flagship (1M, seed 2)",
        )

    xs = np.logspace(np.log10(x.min() * 0.75), np.log10(x.max() * 1.35), 80)
    a_all, b_all, se_all = fit_powerlaw(x, y)
    ax.plot(
        xs, np.exp(b_all) * xs ** a_all, ":", color=C["gray"], lw=1.4,
        label=rf"fit all $N$: slope ${a_all:.2f}\pm{se_all:.2f}$",
    )

    mask = x >= float(a.nmin_fit)
    if mask.sum() >= 2:
        a2, b2, se2 = fit_powerlaw(x[mask], y[mask])
        ax.plot(
            xs[xs >= float(a.nmin_fit)],
            np.exp(b2) * xs[xs >= float(a.nmin_fit)] ** a2,
            "--", color=C["accent"], lw=1.3,
            label=rf"fit $N\geq${_n_label(a.nmin_fit)}: slope ${a2:.2f}\pm{se2:.2f}$",
        )

    if not a.no_floor:
        floor_col = a.floor_col if a.floor_col in per_n.columns else (
            "floor_pt_window_median" if "floor_pt_window_median" in per_n.columns else None)
        floor = float(per_n[floor_col].median()) if floor_col else np.nan
        if np.isfinite(floor) and floor > 0:
            floor_name = "token floor" if floor_col == "floor_pt_window_median" else "floor"
            ax.axhline(floor, color=C["gray"], ls="-.", lw=1.2,
                       label=f"{floor_name} {floor:.1e}")

    if not a.no_target:
        ax.axhline(a.target, color=C["good"], ls="--", lw=1.1, alpha=0.85)
        ax.text(x.min(), a.target * 1.18, rf"target ${a.target:.0e}$",
                color=C["good"], fontsize=9, va="bottom")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(x))
    ax.set_xticklabels([_n_label(v) for v in x])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"training waveforms $N$")
    ax.set_ylabel(r"median full-waveform mismatch")
    if a.title:
        ax.set_title(a.title)
    ax.legend(fontsize="small", frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, a.out)
    print(f"fit all N: slope={a_all:.3f} ± {se_all:.3f}")
    for _, row in per_n.iterrows():
        print(f"  N={int(row.n_train):>8d}  seeds={int(row.n_seeds)}  "
              f"median={row.mm_pt_full_median:.3e}  "
              f"[{row.mm_pt_full_median_min:.3e}, {row.mm_pt_full_median_max:.3e}]")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Table 1 of the paper from one evaluation CSV (either model).

Reads the CSV written by ``paper_figs/fig_context_fraction.py eval`` (theta-only
rows, ``context_fraction == 0``) and prints the rows of the headline table:

  held out (idx >= 1000)          optimised mismatch M      (column mm_pt_full)
  tuning   (idx <  1000)          optimised mismatch M
  held out, chi_eff > 0.4         optimised mismatch M
  held out, gauge-fixed M_gf      no time or phase shift    (column mm_strict_full)

with median, p90, p99 and the share below 1e-3.  Brackets are 95 % bootstrap
intervals (resampling the waveforms, 2000 draws, seed 0) for the median and
the share, as quoted in the paper.

Check it first on the flagship CSV: the held-out row must give
3.25e-4 [3.16, 3.33] and 96.6 % [96.0, 97.2].

Usage (repo root, CPU, seconds)::

    python scripts/headline_table.py results/headline_K12_M1.csv
    python scripts/headline_table.py results/headline_82_avg79.csv --latex
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def boot(v: np.ndarray, stat, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile bootstrap interval of ``stat`` over the waveforms in ``v``."""
    rng = np.random.default_rng(seed)
    draws = np.array([stat(v[rng.integers(0, v.size, v.size)]) for _ in range(n_boot)])
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def row(name: str, v: np.ndarray, target: float) -> dict:
    below = lambda x: 100.0 * float(np.mean(x < target))  # noqa: E731
    return dict(rows=name, n=v.size, median=float(np.median(v)), median_ci=boot(v, np.median),
                p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)),
                below=below(v), below_ci=boot(v, below))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="output of fig_context_fraction.py eval")
    ap.add_argument("--target", type=float, default=1e-3)
    ap.add_argument("--chi-hi", type=float, default=0.4)
    ap.add_argument("--first-heldout", type=int, default=1000, help="rows below this are the tuning rows")
    ap.add_argument("--latex", action="store_true", help="also print the rows as LaTeX")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    if "context_fraction" in df:                           # theta-only rows only
        df = df[df.context_fraction == df.context_fraction.min()]
    meta_p = Path(a.csv).with_suffix(".json")
    if meta_p.is_file():
        m = json.loads(meta_p.read_text())
        print(f"{Path(a.csv).name}: {m.get('n_patches')} tokens, layout {m.get('patch_layout') or 'uniform'}, "
              f"n_steps={m.get('n_steps')} seed={m.get('seed')} amp={m.get('amp_mode')}")
    held, tune = df[df.idx >= a.first_heldout], df[df.idx < a.first_heldout]
    rows = [
        row(f"held out ({len(held)})", held.mm_pt_full.values, a.target),
        row(f"tuning ({len(tune)})", tune.mm_pt_full.values, a.target),
        row(f"held out, chi_eff > {a.chi_hi}", held.mm_pt_full[held.chi_eff > a.chi_hi].values, a.target),
        row("held out, gauge-fixed M_gf", held.mm_strict_full.values, a.target),
    ]
    print(f"\n{'rows':32s} {'n':>5s}  {'median [95% CI]':28s} {'p90':>9s} {'p99':>9s}  below {a.target:g} [95% CI]")
    for r in rows:
        lo, hi = r["median_ci"]; blo, bhi = r["below_ci"]
        print(f"{r['rows']:32s} {r['n']:5d}  {r['median']:.3e} [{lo:.3e}, {hi:.3e}]  "
              f"{r['p90']:.2e} {r['p99']:.2e}  {r['below']:5.1f}% [{blo:.1f}, {bhi:.1f}]")
    if a.latex:
        def sci(x: float, d: int = 2) -> str:
            mant, ex = f"{x:.{d}e}".split("e")
            return f"{mant}\\times10^{{{int(ex)}}}"
        print()
        for r in rows:
            lo, hi = r["median_ci"]; e = int(f"{r['median']:.2e}".split("e")[1])
            print(f"{r['rows']} & ${sci(r['median'])}$ {{\\footnotesize[${lo / 10**e:.2f}$, ${hi / 10**e:.2f}$]}} "
                  f"& ${sci(r['p90'], 1)}$ & ${sci(r['p99'], 1)}$ & ${r['below']:.1f}\\%$ "
                  f"{{\\footnotesize[${r['below_ci'][0]:.1f}$, ${r['below_ci'][1]:.1f}$]}}\\\\")


if __name__ == "__main__":
    main()

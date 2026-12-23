#!/usr/bin/env python
"""Evaluate the v2 scaling models on the local test set and plot the scaling law.

Models
------
N = 16k, 40k, 100k, 251k, 631k
    logs/scaling_v2/N{N}/ft_seed{1,2,3}/checkpoints/avg_7_9.ckpt
N = 1M
    seed 2 (flagship)  models_release/layout82_v1.ckpt
    seed 1             logs/finetune/layout82_recipe_long_seed1/version_0/checkpoints/avg_7_9.ckpt
There is no local 1M seed-3 checkpoint.

Protocol, the same for every model
----------------------------------
local pool ``data/n1000k``, test split, first 1000 rows, theta-only with the
true first token, 12 Euler steps, mean_of=1, seed 1234, PCHIP, fp32.
This is the scaling protocol (rows 0-999).  It is not the held-out paper
headline (rows 1000-4999) and not the learned-first-token score.

Existing CSVs are kept, so a stopped run can be restarted.

    python scripts/run_scaling_v2.py
    python scripts/run_scaling_v2.py --plot-only
    python scripts/run_scaling_v2.py --manifest data/fresh_test_s2026/manifest.parquet \\
        --results results/scaling_v2_fresh --summary results/paper/scaling_summary_v2_fresh.csv \\
        --fig-out fm_scaling_82_fresh
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = (16000, 40000, 100000, 251000, 631000)
SEEDS = (1, 2, 3)


def jobs() -> list[tuple[int, int, Path]]:
    out = []
    for n in SIZES:
        for s in SEEDS:
            out.append((n, s, ROOT / f"logs/scaling_v2/N{n}/ft_seed{s}/checkpoints/avg_7_9.ckpt"))
    out.append((1_000_000, 1, ROOT / "logs/finetune/layout82_recipe_long_seed1/version_0/checkpoints/avg_7_9.ckpt"))
    out.append((1_000_000, 2, ROOT / "models_release/layout82_v1.ckpt"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--manifest", default="data/n1000k/manifest.parquet")
    ap.add_argument("--norm-stats", default="data/n1000k/norm_stats.npz")
    ap.add_argument("--n-waveforms", type=int, default=1000)
    ap.add_argument("--results", default="results/scaling_v2")
    ap.add_argument("--summary", default="results/paper/scaling_summary_v2.csv")
    ap.add_argument("--fig-out", default="fm_scaling_82")
    ap.add_argument("--plot-only", action="store_true", help="skip evaluation; rebuild the summary and figure")
    ap.add_argument("--force", action="store_true", help="re-evaluate even if the CSV already exists")
    ap.add_argument("--dry-run", action="store_true", help="list the checkpoints and exit")
    a = ap.parse_args()

    missing = [str(p.relative_to(ROOT)) for _, _, p in jobs() if not p.is_file()]
    if missing:
        raise SystemExit("missing checkpoints:\n  " + "\n  ".join(missing))
    for path in (a.manifest, a.norm_stats):
        if not (ROOT / path).is_file():
            raise SystemExit(f"missing {path}")

    print(f"{len(jobs())} models  manifest={a.manifest}  rows=0..{a.n_waveforms - 1}")
    for n, s, ckpt in jobs():
        print(f"  N={n:<8d} seed={s}  {ckpt.relative_to(ROOT)}")
    if a.dry_run:
        return

    if not a.plot_only:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available; the evaluation needs the GPU")

    res = ROOT / a.results
    res.mkdir(parents=True, exist_ok=True)
    if not a.plot_only:
        for n, s, ckpt in jobs():
            csv = res / f"N{n}_seed{s}.csv"
            if csv.is_file() and not a.force:
                print(f"skip {csv.relative_to(ROOT)}")
                continue
            cmd = [
                a.python, str(ROOT / "paper_figs/fig_context_fraction.py"), "eval",
                "--checkpoint", str(ckpt),
                "--manifest", a.manifest, "--norm-stats", a.norm_stats,
                "--split", "test", "--n-waveforms", str(a.n_waveforms), "--fractions", "0",
                "--n-steps", "12", "--mean-of", "1", "--seed", "1234", "--amp-mode", "pchip",
                "--out", str(csv),
            ]
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)

    expected = [res / f"N{n}_seed{s}.csv" for n, s, _ in jobs()]
    absent = [str(p.relative_to(ROOT)) for p in expected if not p.is_file()]
    if absent:
        raise SystemExit("missing eval CSVs:\n  " + "\n  ".join(absent))

    summary = ROOT / a.summary
    subprocess.run([
        a.python, str(ROOT / "scripts/make_scaling_summary.py"),
        "--glob", f"{a.results}/N*_seed*.csv", "--out", str(summary),
    ], cwd=ROOT, check=True)
    subprocess.run([
        a.python, str(ROOT / "paper_figs/fig_scaling_final.py"),
        "--summary", str(summary), "--out", a.fig_out, "--nmin-fit", "100000",
    ], cwd=ROOT, check=True)
    print(f"figure: paper_figs/out/{a.fig_out}.pdf")
    print(f"summary: {summary.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

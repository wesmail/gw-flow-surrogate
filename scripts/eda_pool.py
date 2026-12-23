#!/usr/bin/env python
"""Exploratory plots of a waveform pool. No model and no training.

Reads the pool manifest and a sample of waveforms, then writes:

  paper_figs/out/eda_coverage.pdf     parameter coverage of each split
  paper_figs/out/eda_waveforms.pdf    a few test waveforms
  paper_figs/out/eda_cycles.pdf       (2,2) cycles against mass ratio and spin

    python scripts/eda_pool.py --manifest data/n1000k/manifest.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper_figs"))
from style import C, apply_style, save  # noqa: E402

SPLIT_COLOR = {"train": C["fm"], "val": C["good"], "test": C["accent"], "ood": "#6B3FA0"}


def shard_path(manifest: Path, file_path: str) -> Path:
    path = Path(file_path)
    if path.is_file():
        return path
    local = manifest.parent / path.name
    if local.is_file():
        return local
    raise FileNotFoundError(file_path)


def load_wave(manifest: Path, row: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(shard_path(manifest, str(row.file_path)), "r") as f:
        i = int(row.row_index)
        t = np.asarray(f["t"][:], dtype=np.float64)
        log_a = np.asarray(f["log_a"][i], dtype=np.float64).reshape(-1)
        phi = np.asarray(f["phi"][i], dtype=np.float64).reshape(-1)
    n = min(len(t), len(log_a), len(phi))
    return t[:n], log_a[:n], phi[:n]


def cycles_to_peak(phi: np.ndarray, peak: int) -> float:
    peak = int(np.clip(peak, 1, len(phi) - 1))
    return abs(float(phi[peak] - phi[0])) / (2.0 * np.pi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/n1000k/manifest.parquet")
    ap.add_argument("--n-cycles", type=int, default=400, help="test waveforms used for the cycle plot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-prefix", default="eda")
    a = ap.parse_args()

    manifest = Path(a.manifest)
    man = pd.read_parquet(manifest)
    man["chi_eff"] = (man.q * man.chi1z + man.chi2z) / (man.q + 1.0)
    print(f"{manifest}: {len(man)} rows")
    print(man.split.value_counts().to_string())
    for split, part in man.groupby("split"):
        print(f"{split}: q {part.q.min():.4f}..{part.q.max():.4f}  "
              f"chi1z {part.chi1z.min():.4f}..{part.chi1z.max():.4f}  "
              f"chi2z {part.chi2z.min():.4f}..{part.chi2z.max():.4f}")

    apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for split, part in man.groupby("split"):
        take = part.sample(n=min(len(part), 4000), random_state=a.seed)
        ax[0].scatter(take.q, take.chi_eff, s=4, alpha=0.35, c=SPLIT_COLOR.get(split, "k"),
                      label=f"{split} ({len(part)})", linewidths=0)
        ax[1].scatter(take.chi1z, take.chi2z, s=4, alpha=0.35, c=SPLIT_COLOR.get(split, "k"),
                      label=split, linewidths=0)
    ax[0].set_xlabel(r"mass ratio $q$")
    ax[0].set_ylabel(r"$\chi_{\mathrm{eff}}$")
    ax[0].legend(frameon=False, markerscale=3)
    ax[1].set_xlabel(r"$\chi_{1z}$")
    ax[1].set_ylabel(r"$\chi_{2z}$")
    fig.tight_layout()
    save(fig, f"{a.out_prefix}_coverage")
    plt.close(fig)

    test = man[man.split == "test"]
    picks = [
        test.iloc[(test.q - 1.2).abs().argmin()],
        test.iloc[(test.q - 4.0).abs().argmin()],
        test.loc[test.chi_eff.idxmax()],
        test.loc[test.chi_eff.idxmin()],
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.4), sharex=True)
    for ax, row in zip(axes.ravel(), picks):
        t, log_a, phi = load_wave(manifest, row)
        h = np.exp(log_a) * np.cos(phi)
        ax.plot(t, h, color=C["fm"], lw=0.6)
        ax.set_title(rf"$q={row.q:.2f}$, $\chi_{{\mathrm{{eff}}}}={row.chi_eff:.2f}$", fontsize=9)
        ax.set_ylabel(r"$h_{+}$")
    for ax in axes[1]:
        ax.set_xlabel(r"$t/M$")
    fig.tight_layout()
    save(fig, f"{a.out_prefix}_waveforms")
    plt.close(fig)

    sample = test.sample(n=min(a.n_cycles, len(test)), random_state=a.seed)
    q, chi, cyc = [], [], []
    for _, row in sample.iterrows():
        _, _, phi = load_wave(manifest, row)
        q.append(float(row.q))
        chi.append(float(row.chi_eff))
        cyc.append(cycles_to_peak(phi, int(row.peak_index)))
    q, chi, cyc = map(np.asarray, (q, chi, cyc))
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.6))
    ax[0].scatter(q, cyc, s=10, c=chi, cmap="coolwarm", linewidths=0)
    ax[0].set_xlabel(r"mass ratio $q$")
    ax[0].set_ylabel("GW cycles to the peak")
    sc = ax[1].scatter(chi, cyc, s=10, c=q, cmap="viridis", linewidths=0)
    ax[1].set_xlabel(r"$\chi_{\mathrm{eff}}$")
    ax[1].set_ylabel("GW cycles to the peak")
    fig.colorbar(sc, ax=ax[1], label=r"$q$")
    fig.tight_layout()
    save(fig, f"{a.out_prefix}_cycles")
    plt.close(fig)
    print(f"cycles on {len(cyc)} test waveforms: min {cyc.min():.1f}, median {np.median(cyc):.1f}, max {cyc.max():.1f}")


if __name__ == "__main__":
    main()

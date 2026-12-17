#!/usr/bin/env python
"""Normalisation statistics for a variable-length patch layout. Run once, before training.

A layout (models/patch_layout.py) has runs of patches of different length, and
the token content has a different size in each run (the phase advance of a
256-sample patch is about 8 times that of a 32-sample patch). The network works
best on numbers of order one, so every run gets its own statistics:

    log-amplitude   mean, std
    phase advance   mean, std
    residuals       std (their mean is ~0 by construction)

The layout is read from the SAME config file that training uses, so the two
cannot disagree. The result is written where that config expects it
(model.layout_stats_path) and ends up inside every checkpoint.

    python scripts/make_layout_stats.py --config configs/layout82_overrides.yaml \\
        --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
from datasets.datamodule import _collate_batch  # noqa: E402
from datasets.waveform_dataset import WaveformPatchDataset  # noqa: E402
from models.patch_layout import PatchLayout  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="override config with model.patch_layout")
    ap.add_argument("--manifest", default="data/n1000k/manifest.parquet")
    ap.add_argument("--norm-stats", default="data/n1000k/norm_stats.npz", help="only needed to open the dataset")
    ap.add_argument("--n-values", type=int, default=32, help="phase values per token (= model.patch_len)")
    ap.add_argument("--n-waveforms", type=int, default=20000, help="training waveforms to average over")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--out", default=None, help="default: model.layout_stats_path of the config")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    model_cfg = yaml.safe_load(Path(a.config).read_text())["model"]
    out = Path(a.out or model_cfg["layout_stats_path"])
    layout = PatchLayout(model_cfg["patch_layout"], n_values=a.n_values).to(a.device)
    print(layout.describe())

    # The first rows of the training split in file order: only the first shard(s) are read.
    ds = WaveformPatchDataset(a.manifest, split="train", patch_len=a.n_values, context_patches=1,
                              norm_stats_path=a.norm_stats, preload=False)
    n = min(len(ds), a.n_waveforms)
    loader = DataLoader(Subset(ds, range(n)), batch_size=a.batch_size, collate_fn=_collate_batch, shuffle=False)

    # Running sums per run, in float64 (the tracks are float32, as in training).
    n_runs = len(layout.runs)
    sums = {k: torch.zeros(n_runs, dtype=torch.float64, device=a.device) for k in ("la", "la2", "dp", "dp2", "res2")}
    count_tok = torch.zeros(n_runs, dtype=torch.float64, device=a.device)      # tokens seen per run
    run = layout.run_of_token
    with torch.no_grad():
        for batch in loader:
            la, dphi, res = layout.raw_features(batch["log_a_track"][:, 0].to(a.device),
                                                batch["phi_track"][:, 0].to(a.device))
            la, dphi, res = la.double(), dphi.double(), res.double()
            for key, value in (("la", la), ("la2", la ** 2), ("dp", dphi), ("dp2", dphi ** 2),
                               ("res2", (res ** 2).mean(-1))):
                sums[key].index_add_(0, run, value.sum(0))                     # add every token to its run
            count_tok.index_add_(0, run, torch.full_like(run, la.shape[0], dtype=torch.float64))

    mean = lambda key: (sums[key] / count_tok).cpu().numpy()  # noqa: E731
    stats = dict(la_mean=mean("la"), la_std=np.sqrt(mean("la2") - mean("la") ** 2),
                 dphi_mean=mean("dp"), dphi_std=np.sqrt(mean("dp2") - mean("dp") ** 2),
                 res_std=np.sqrt(mean("res2")))
    layout.set_stats(stats)                                                    # also checks that every std is > 0

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, runs=np.asarray(layout.runs), n_values=a.n_values, n_waveforms=n, manifest=str(a.manifest), **stats)

    print(f"{n} training waveforms")
    print(f"{'run':>4} {'patch':>6} {'count':>6} {'log-amp mean':>13} {'std':>8} {'advance mean [rad]':>19} {'std':>8} "
          f"{'residual std [rad]':>19}")
    for r, (length, count) in enumerate(layout.runs):
        print(f"{r:>4} {length:>6} {count:>6} {stats['la_mean'][r]:>13.4f} {stats['la_std'][r]:>8.4f} "
              f"{stats['dphi_mean'][r]:>19.4f} {stats['dphi_std'][r]:>8.4f} {stats['res_std'][r]:>19.3e}")
    print("->", out)


if __name__ == "__main__":
    main()

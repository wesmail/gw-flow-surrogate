#!/usr/bin/env python
"""Accuracy test: generate S patches per Transformer step, using the trained horizons.

Training already teaches the head to predict the next 1..K patches from one
context (horizon embeddings E_1..E_K), but generation only uses E_1. Here the
context after patch j is used to draw patches j+1 .. j+S (S <= K), then those S
patches are fed back and the next S are drawn. No retraining.

In a production implementation this means 319/S sequential Transformer steps
instead of 319 (S = 4: 80 steps). THIS SCRIPT ONLY MEASURES ACCURACY: it pushes
the S patches through the cache one at a time, so it is not faster.

Stride 1 is exactly `model.generate` (same noise order), so its numbers must
reproduce the frozen-protocol evaluation of the same rows.

    python scripts/eval_stride.py --checkpoint "$FT" \\
        --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \\
        --n-waveforms 1000 --n-steps 12 --strides 1 2 4 --out results/stride.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
from datasets.datamodule import _collate_batch  # noqa: E402
from datasets.patchify import n_patches_for  # noqa: E402
from datasets.waveform_dataset import WaveformPatchDataset  # noqa: E402
from models.amp_interp import log_amp_per_sample  # noqa: E402
from models.lightning_module import GWFlowSurrogateLit  # noqa: E402


@torch.no_grad()
def generate_stride(model, seed_features, theta, n_generate, n_steps, stride, temperature=1.0):
    """(B, n_generate, D): `stride` patches per context, horizons 1..stride."""
    E = model.horizon_emb.weight
    z, past = model.encode(seed_features, theta, use_cache=True)
    ctx = z[:, -1]
    feats: list[torch.Tensor] = []
    while len(feats) < n_generate:
        m = min(stride, n_generate - len(feats))
        new = [model.head.sample(ctx + E[k][None], model.feat_dim, n_steps, temperature) for k in range(m)]
        feats += new
        if len(feats) < n_generate:
            for tok in new:                                  # cache API takes one token at a time
                z, past = model.encode(tok[:, None], theta, past_kv=past, use_cache=True)
            ctx = z[:, -1]
    return torch.stack(feats, dim=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--norm-stats", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--first-row", type=int, default=0, help="0 = tuning rows; headline rows start at 1000")
    ap.add_argument("--n-waveforms", type=int, default=1000)
    ap.add_argument("--n-steps", type=int, default=12)
    ap.add_argument("--strides", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--amp-mode", default="pchip", choices=("constant", "linear", "pchip"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/stride.csv")
    a = ap.parse_args()

    dev = torch.device(a.device)
    lit = GWFlowSurrogateLit.load_from_checkpoint(a.checkpoint, map_location=dev).eval().to(dev)
    P, rscale, K = int(lit.hparams.patch_len), float(lit.hparams.residual_scale), int(lit.hparams.num_horizons)
    if max(a.strides) > K or min(a.strides) < 1:
        raise SystemExit(f"strides must be between 1 and the number of trained horizons ({K})")
    ds = WaveformPatchDataset(a.manifest, split=a.split, patch_len=P, context_patches=1,
                              norm_stats_path=a.norm_stats, preload=False)
    N = n_patches_for(ds.n_time, P); usable = N * P
    from paper_figs.protocol_utils import checkpoint_layout  # noqa: E402
    layout = checkpoint_layout(lit, ds.n_time, a.amp_mode)      # None = uniform flagship (path unchanged)
    if layout is not None:                                 # variable-length layout stored in the checkpoint
        N, usable = layout.n_tokens, layout.total
    row0 = a.first_row; row1 = min(len(ds), row0 + a.n_waveforms); bs = a.batch_size
    if row1 <= row0:
        raise SystemExit(f"no rows: split {a.split!r} has {len(ds)} waveforms, first row {row0}")
    print(f"rows {row0}..{row1 - 1}; {N} patches; n_steps={a.n_steps} seed={a.seed} amp={a.amp_mode}; "
          f"strides {a.strides}")

    s_frac = torch.arange(P, device=dev, dtype=torch.float64) / P

    def reconstruct(feat, b):
        feat = feat.double()
        if layout is not None:                     # the layout's own decoder, as in training
            return layout.waveform(feat)
        la_m = b["norm_log_a_mean"][:, :1].double(); la_s = b["norm_log_a_std"][:, :1].double()
        dp_m = b["norm_dphi_mean"][:, :1].double(); dp_s = b["norm_dphi_std"][:, :1].double()
        la = log_amp_per_sample(feat[..., 0] * la_s + la_m, P, a.amp_mode)
        dphi = feat[..., 1] * dp_s + dp_m
        res = feat[..., 2:2 + P] * rscale
        bnd = torch.cumsum(dphi, dim=1) - dphi
        phase = (bnd[..., None] + s_frac * dphi[..., None] + res).reshape(feat.shape[0], -1)
        return torch.exp(la) * torch.exp(-1j * phase)

    nfft = 1 << int(np.ceil(np.log2(2 * usable)))

    def mm_pt(F1, n1, F2, n2):
        xc = torch.fft.ifft(F1.conj() * F2)
        return 1 - xc.abs().amax(dim=1) / (n1 * n2)

    rows = []
    with torch.no_grad():
        for bi in range(row0 // bs, (row1 - 1) // bs + 1):
            lo, hi = bi * bs, min((bi + 1) * bs, len(ds))
            batch = next(iter(DataLoader(Subset(ds, range(lo, hi)), batch_size=bs,
                                         collate_fn=_collate_batch, shuffle=False)))
            b = lit._patchify_batch({k: v.to(dev) for k, v in batch.items()})
            feat = b["token_features"]
            la_o = b["log_a_track"][:, 0, :usable].double(); ph_o = b["phi_track"][:, 0, :usable].double()
            ho = torch.exp(la_o) * torch.exp(-1j * (ph_o - ph_o[:, :1]))
            Fo, no = torch.fft.fft(ho, nfft), torch.linalg.vector_norm(ho, dim=1)
            pk = ho.abs().argmax(dim=1)
            ar = torch.arange(feat.shape[0], device=dev)
            res = {}
            for S in a.strides:
                torch.manual_seed(a.seed + bi)               # the evaluation's seed rule
                gen = generate_stride(lit.model, feat[:, :1], b["theta"], N - 1, a.n_steps, S, a.temperature)
                hp = reconstruct(torch.cat([feat[:, :1], gen], dim=1), b)
                mm = mm_pt(Fo, no, torch.fft.fft(hp, nfft), torch.linalg.vector_norm(hp, dim=1))
                rel = torch.from_numpy(np.unwrap((hp * ho.conj()).angle().cpu().numpy(), axis=1)).to(dev)
                res[S] = (mm.cpu().numpy(), (rel[ar, pk] - rel[:, 0]).cpu().numpy())
            th = b["theta"].double().cpu().numpy()
            for j in range(hi - lo):
                idx = lo + j
                if idx < row0 or idx >= row1:
                    continue
                r = dict(idx=idx, q=th[j, 0], chi1z=th[j, 1], chi2z=th[j, 2])
                for S in a.strides:
                    r[f"mm_stride{S}"] = res[S][0][j]; r[f"dphi_peak_stride{S}"] = res[S][1][j]
                rows.append(r)
            print(f"  {min(hi, row1) - row0}/{row1 - row0}")

    d = pd.DataFrame(rows)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    n_gen = N - 1
    print(f"\n{len(d)} waveforms")
    print(f"{'stride':>7} {'Transformer steps':>18} {'median mismatch':>16} {'p90':>10} {'below 1e-3':>11} "
          f"{'|dphi| at peak':>15}")
    for S in a.strides:
        m = d[f"mm_stride{S}"]
        print(f"{S:>7} {int(np.ceil(n_gen / S)):>18} {m.median():>16.2e} {m.quantile(.9):>10.2e} "
              f"{100 * (m < 1e-3).mean():>10.1f}% {d[f'dphi_peak_stride{S}'].abs().median():>11.3f} rad")
    print("->", out)


if __name__ == "__main__":
    main()

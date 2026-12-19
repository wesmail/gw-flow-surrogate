#!/usr/bin/env python
"""Learn the first patch from theta, then check what it costs in accuracy.

Generation starts from the first token of the waveform: 16 M (one 32-sample
patch) for the uniform flagship, 128 M (one 256-sample patch) for a layout model
such as the 82-token v2 model. In the paper and in PE that token is taken from
NRHybSur3dq8, which (a) makes the surrogate depend on the reference model and
(b) costs a full reference evaluation per likelihood.

Both token formats work; the script reads the format from the checkpoint and
the network remembers it (models/first_patch_net.check_first_patch). A layout
network depends only on the data and the layout's statistics, not on the
model's weights: one network serves every checkpoint trained with the same
layout statistics (e.g. both v2 seeds).

    # 1. fit (minutes): reads the first patch of --n-train training waveforms
    python scripts/first_patch_tool.py fit --checkpoint "$FT" \\
        --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \\
        --n-train 20000 --out first_patch.pt

    # 2. accuracy with the true vs the learned first patch (tuning rows)
    python scripts/first_patch_tool.py eval --checkpoint "$FT" --first-patch first_patch.pt \\
        --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \\
        --n-waveforms 1000 --n-steps 12 --out results/first_patch_eval.csv

The checkpoint is only used in `fit` for its patch length and residual scale.
"""
from __future__ import annotations

import argparse
import sys
import time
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
from models.first_patch_net import (FirstPatchNet, check_first_patch, layout_key,  # noqa: E402
                                    load_first_patch, save_first_patch)
from models.lightning_module import GWFlowSurrogateLit  # noqa: E402


def _first_tokens(lit, manifest, norm_stats, split, n, dev, batch_size=256):
    """(theta (n,3), first token (n,D), norm stds) for the first n rows of a split."""
    P = int(lit.hparams.patch_len)
    ds = WaveformPatchDataset(manifest, split=split, patch_len=P, context_patches=1,
                              norm_stats_path=norm_stats, preload=False)
    n = min(n, len(ds))
    th, tok, stds = [], [], None
    t0 = time.time()
    for i, batch in enumerate(DataLoader(Subset(ds, range(n)), batch_size=batch_size,
                                         collate_fn=_collate_batch, shuffle=False)):
        b = lit._patchify_batch({k: v.to(dev) for k, v in batch.items()})
        th.append(b["theta"].float().cpu()); tok.append(b["token_features"][:, 0].float().cpu())
        if stds is None:
            stds = (float(b["norm_log_a_std"][0, 0]), float(b["norm_dphi_std"][0, 0]))
        if (i + 1) % 20 == 0:
            print(f"  {split}: {min((i + 1) * batch_size, n)}/{n}  ({time.time() - t0:.0f} s)")
    return torch.cat(th), torch.cat(tok), stds


def run_fit(a) -> None:
    dev = torch.device(a.device)
    lit = GWFlowSurrogateLit.load_from_checkpoint(a.checkpoint, map_location=dev).eval().to(dev)
    layout = getattr(lit, "layout", None)        # None = uniform flagship (path unchanged)
    rscale = float(lit.hparams.residual_scale)
    with torch.no_grad():
        xt, yt, (la_s, dp_s) = _first_tokens(lit, a.manifest, a.norm_stats, "train", a.n_train, dev)
        xv, yv, _ = _first_tokens(lit, a.manifest, a.norm_stats, "val", a.n_val, dev)
    zone0 = None
    if layout is not None:                         # the first token is normalised with zone 0's statistics
        la_s, dp_s, rscale = float(layout.la_std[0]), float(layout.dphi_std[0]), float(layout.res_std[0])
        zone0 = [float(layout.la_mean[0]), float(layout.la_std[0]), float(layout.dphi_mean[0]),
                 float(layout.dphi_std[0]), float(layout.res_std[0])]
        print("layout:", layout.describe(), f"| first token = {int(layout.lengths[0])} samples")
    D = yt.shape[1]
    print(f"{len(xt)} train / {len(xv)} validation first patches, {D} features each")

    torch.manual_seed(a.seed)
    net = FirstPatchNet(D, a.width, a.depth).to(dev)
    net.y_mean.copy_(yt.mean(0)); net.y_std.copy_(yt.std(0).clamp_min(1e-6))
    xt, yt, xv, yv = xt.to(dev), yt.to(dev), xv.to(dev), yv.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    bs = min(a.batch_size, len(xt))
    for step in range(a.steps):
        idx = torch.randint(0, len(xt), (bs,), device=dev)
        loss = (((net(xt[idx])[:, 0] - yt[idx]) / net.y_std) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if (step + 1) % max(a.steps // 5, 1) == 0:
            print(f"  step {step + 1}/{a.steps}  loss {loss.item():.2e}")

    with torch.no_grad():
        e = (net(xv)[:, 0] - yv).double()
    P = D - 2
    print("\nvalidation error of the learned first patch (rms, physical units):")
    print(f"  phase advance over the patch : {float(e[:, 1].pow(2).mean().sqrt()) * dp_s:.2e} rad")
    print(f"  log-amplitude                : {float(e[:, 0].pow(2).mean().sqrt()) * la_s:.2e}")
    print(f"  phase shape inside the patch : {float(e[:, 2:2 + P].pow(2).mean().sqrt()) * rscale:.2e} rad")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_first_patch(net, a.out, n_train=len(xt), steps=a.steps, checkpoint=str(a.checkpoint),
                     layout=layout_key(lit), zone0_stats=zone0)
    print("->", a.out)


def run_eval(a) -> None:
    dev = torch.device(a.device)
    lit = GWFlowSurrogateLit.load_from_checkpoint(a.checkpoint, map_location=dev).eval().to(dev)
    net = load_first_patch(a.first_patch, dev)
    check_first_patch(net, lit)
    P, rscale = int(lit.hparams.patch_len), float(lit.hparams.residual_scale)
    ds = WaveformPatchDataset(a.manifest, split=a.split, patch_len=P, context_patches=1,
                              norm_stats_path=a.norm_stats, preload=False)
    from paper_figs.protocol_utils import checkpoint_layout  # noqa: E402
    layout = checkpoint_layout(lit, ds.n_time, a.amp_mode)   # None = uniform flagship (path unchanged)
    if layout is None:
        N = n_patches_for(ds.n_time, P); usable = N * P
    else:
        N, usable = layout.n_tokens, layout.total
    row0 = a.first_row; row1 = min(len(ds), row0 + a.n_waveforms); bs = a.batch_size
    if row1 <= row0:
        raise SystemExit(f"no rows: split {a.split!r} has {len(ds)} waveforms, first row {row0}")
    print(f"rows {row0}..{row1 - 1}; {N} patches; n_steps={a.n_steps} seed={a.seed} amp={a.amp_mode}")
    s_frac = torch.arange(P, device=dev, dtype=torch.float64) / P

    def reconstruct(feat, b):
        if layout is not None:                                # the layout's own decoder, fp64
            return layout.waveform(feat.double())
        feat = feat.double()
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
            pk = ho.abs().argmax(dim=1); ar = torch.arange(feat.shape[0], device=dev)
            res = {}
            for name, first in (("true", feat[:, :1]), ("learned", net(b["theta"]).to(feat.dtype))):
                torch.manual_seed(a.seed + bi)               # the evaluation's seed rule
                gen = lit.model.generate(first, b["theta"], N - 1, n_steps=a.n_steps, n_samples=1,
                                         temperature=1.0, mean_of=1)[:, 0]
                hp = reconstruct(torch.cat([first, gen], dim=1), b)
                mm = mm_pt(Fo, no, torch.fft.fft(hp, nfft), torch.linalg.vector_norm(hp, dim=1))
                rel = torch.from_numpy(np.unwrap((hp * ho.conj()).angle().cpu().numpy(), axis=1)).to(dev)
                res[name] = (mm.cpu().numpy(), (rel[ar, pk] - rel[:, 0]).cpu().numpy())
            th = b["theta"].double().cpu().numpy()
            for j in range(hi - lo):
                idx = lo + j
                if row0 <= idx < row1:
                    rows.append(dict(idx=idx, q=th[j, 0], chi1z=th[j, 1], chi2z=th[j, 2],
                                     mm_true=res["true"][0][j], mm_learned=res["learned"][0][j],
                                     dphi_peak_true=res["true"][1][j], dphi_peak_learned=res["learned"][1][j]))
            print(f"  {min(hi, row1) - row0}/{row1 - row0}")

    d = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); d.to_csv(a.out, index=False)
    print(f"\n{len(d)} waveforms")
    print(f"{'first patch':>12} {'median mismatch':>16} {'p90':>10} {'p99':>10} {'below 1e-3':>11} {'|dphi| at peak':>15}")
    for name in ("true", "learned"):
        m = d[f"mm_{name}"]
        print(f"{name:>12} {m.median():>16.2e} {m.quantile(.9):>10.2e} {m.quantile(.99):>10.2e} "
              f"{100 * (m < 1e-3).mean():>10.1f}% {d[f'dphi_peak_{name}'].abs().median():>11.3f} rad")
    r = d.mm_learned / d.mm_true
    print(f"per waveform, learned / true: median {r.median():.2f}, p90 {r.quantile(.9):.2f}, max {r.max():.1f}")
    print("->", a.out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--manifest", required=True)
        p.add_argument("--norm-stats", required=True)
        p.add_argument("--seed", type=int, default=1234 if name == "eval" else 0)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name == "fit":
            p.add_argument("--n-train", type=int, default=20000)
            p.add_argument("--n-val", type=int, default=2000)
            p.add_argument("--width", type=int, default=256)
            p.add_argument("--depth", type=int, default=3)
            p.add_argument("--steps", type=int, default=20000)
            p.add_argument("--batch-size", type=int, default=2048)
            p.add_argument("--lr", type=float, default=2e-3)
            p.add_argument("--out", default="first_patch.pt")
        else:
            p.add_argument("--first-patch", required=True)
            p.add_argument("--split", default="test")
            p.add_argument("--first-row", type=int, default=0)
            p.add_argument("--n-waveforms", type=int, default=1000)
            p.add_argument("--n-steps", type=int, default=12)
            p.add_argument("--batch-size", type=int, default=64)
            p.add_argument("--amp-mode", default="pchip", choices=("constant", "linear", "pchip"))
            p.add_argument("--out", default="results/first_patch_eval.csv")
    a = ap.parse_args()
    (run_fit if a.cmd == "fit" else run_eval)(a)


if __name__ == "__main__":
    main()

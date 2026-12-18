#!/usr/bin/env python
"""How much of the mismatch is caused by feeding the model its own outputs?

For the same test waveforms, four ways of building the waveform are compared
with the reference (same decoding, same mismatch as scripts/eval_stride.py):

  floor   every token is the TRUE token. Nothing is predicted.
          -> error of the patch representation itself (lower limit).
  tf      "teacher-forced": every patch is predicted from the TRUE history.
          The per-patch errors still add up in the phase, but the model never
          sees its own mistakes.  -> best case for any fix of the drift.
  free    normal generation: every patch is predicted from the model's OWN
          earlier patches (stride 1 of eval_stride.py, same seed rule).

  tf_dphi / tf_amp / tf_res   teacher-forced, but only ONE part of the token is
          taken from the prediction (phase advance / log-amplitude / in-patch
          phase shape); the other parts are true. -> which part carries the
          per-patch error.

A second table shows WHERE along the waveform the phase error is made: the
error of the phase advance, summed over the tokens of each time zone, in radians
(teacher-forced and free-running).  The zones are the runs of a variable-length
layout; a uniform (flagship) checkpoint is binned at the same times
(--zone-edges), so the two kinds of model can be compared zone by zone.

Reading the result:
  free  >> tf   the feedback (model reading its own outputs) is the limit;
                training on own outputs can gain up to the factor free/tf.
  free  ~  tf   the per-patch error is the limit; only a better network or
                more data helps.
  tf    ~  floor  the network is as good as the representation allows.

Works for the uniform flagship layout and for variable-length layouts
(models/patch_layout.py); the layout is read from the checkpoint.

No training. Run from the repo root:

    python scripts/eval_teacher_forced.py --checkpoint "$FT" \\
        --manifest data/n1000k/manifest.parquet --norm-stats data/n1000k/norm_stats.npz \\
        --first-row 0 --n-waveforms 1000 --n-steps 12 --out results/teacher_forced.csv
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

MODES = ("floor", "tf", "tf_dphi", "tf_amp", "tf_res", "free")
LABEL = dict(floor="true tokens (floor)", tf="teacher-forced", tf_dphi="  only phase advance predicted",
             tf_amp="  only log-amplitude predicted", tf_res="  only in-patch shape predicted",
             free="free-running (normal)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--norm-stats", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--first-row", type=int, default=0, help="0 = tuning rows; headline rows start at 1000")
    ap.add_argument("--n-waveforms", type=int, default=1000)
    ap.add_argument("--n-steps", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--amp-mode", default="pchip", choices=("constant", "linear", "pchip"))
    ap.add_argument("--skip-free", action="store_true", help="do not run the (slow) free-running generation")
    ap.add_argument("--zone-edges", type=int, nargs="*", default=[8960, 9888, 10096],
                    help="samples where a new time zone starts (uniform checkpoints; layouts use their runs)")
    ap.add_argument("--t-start", type=float, default=-5000.0, help="time of the first sample [M] (labels only)")
    ap.add_argument("--dt", type=float, default=0.5, help="sample spacing [M] (labels only)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/teacher_forced.csv")
    a = ap.parse_args()

    dev = torch.device(a.device)
    lit = GWFlowSurrogateLit.load_from_checkpoint(a.checkpoint, map_location=dev).eval().to(dev)
    model = lit.model
    P, rscale, D = int(lit.hparams.patch_len), float(lit.hparams.residual_scale), model.feat_dim
    ds = WaveformPatchDataset(a.manifest, split=a.split, patch_len=P, context_patches=1,
                              norm_stats_path=a.norm_stats, preload=False)
    from paper_figs.protocol_utils import checkpoint_layout  # noqa: E402
    layout = checkpoint_layout(lit, ds.n_time, a.amp_mode)  # None = uniform flagship layout
    if layout is None:
        N = n_patches_for(ds.n_time, P); usable = N * P
    else:                                            # variable-length layout stored in the checkpoint
        N, usable = layout.n_tokens, layout.total
    row0 = a.first_row; row1 = min(len(ds), row0 + a.n_waveforms); bs = a.batch_size

    # Time zones for the per-zone phase table: zone index of every token, and the zone borders in samples.
    if layout is None:
        borders = [0, *[e for e in a.zone_edges if 0 < e < usable], usable]
        zone_of = np.searchsorted(np.asarray(borders[1:-1]), np.arange(N) * P, side="right")
    else:
        borders = [*layout._smp0, layout.total]
        zone_of = layout.run_of_token.cpu().numpy()
    zones = [(z, torch.as_tensor(zone_of[1:] == z, device=dev)) for z in range(len(borders) - 1)]   # tokens 1..N-1
    if row1 <= row0:
        raise SystemExit(f"no rows: split {a.split!r} has {len(ds)} waveforms, first row {row0}")
    modes = [m for m in MODES if not (a.skip_free and m == "free")]
    print(f"rows {row0}..{row1 - 1}; {N} patches; n_steps={a.n_steps} T={a.temperature} seed={a.seed} "
          f"amp={a.amp_mode}")

    s_frac = torch.arange(P, device=dev, dtype=torch.float64) / P

    def reconstruct(feat, b):                       # identical to scripts/eval_stride.py
        feat = feat.double()
        if layout is not None:                      # the layout's own decoder (same as in training)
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
            feat, theta = b["token_features"], b["theta"]
            B = feat.shape[0]
            la_o = b["log_a_track"][:, 0, :usable].double(); ph_o = b["phi_track"][:, 0, :usable].double()
            ho = torch.exp(la_o) * torch.exp(-1j * (ph_o - ph_o[:, :1]))
            Fo, no = torch.fft.fft(ho, nfft), torch.linalg.vector_norm(ho, dim=1)
            pk = ho.abs().argmax(dim=1)
            ar = torch.arange(B, device=dev)

            # teacher-forced: token j+1 from the TRUE tokens 0..j, all j in one pass
            z, _ = model.encode(feat, theta)
            cond = (z[:, :N - 1] + model.horizon_emb.weight[0]).reshape(-1, z.shape[-1])
            torch.manual_seed(a.seed + bi)
            pred = model.head.sample(cond, D, a.n_steps, a.temperature).view(B, N - 1, D).to(feat.dtype)
            true = feat[:, 1:N]

            def mix(sl):                             # predicted features in slice `sl`, true elsewhere
                t = true.clone(); t[..., sl] = pred[..., sl]
                return torch.cat([feat[:, :1], t], dim=1)

            toks = dict(floor=feat[:, :N], tf=torch.cat([feat[:, :1], pred], dim=1),
                        tf_amp=mix(slice(0, 1)), tf_dphi=mix(slice(1, 2)), tf_res=mix(slice(2, 2 + P)))
            if "free" in modes:
                torch.manual_seed(a.seed + bi)       # the evaluation's seed rule
                gen = model.generate(feat[:, :1], theta, n_generate=N - 1, n_steps=a.n_steps,
                                     temperature=a.temperature)
                toks["free"] = torch.cat([feat[:, :1], gen.reshape(B, N - 1, D).to(feat.dtype)], dim=1)

            # phase-advance error of every predicted token in radians, summed inside each time zone
            if layout is None:
                sig, mu = b["norm_dphi_std"][:, :1].double(), b["norm_dphi_mean"][:, :1].double()
            else:
                run = layout.run_of_token[1:N]
                sig, mu = layout.dphi_std[run], layout.dphi_mean[run]
            adv = true[..., 1].double() * sig + mu                              # true advance per token [rad]
            err = {"tf": (pred[..., 1] - true[..., 1]).double() * sig}
            if "free" in modes:
                err["free"] = (toks["free"][:, 1:, 1] - true[..., 1]).double() * sig
            zone_cols = {}
            for z, mask in zones:
                zone_cols[f"adv_z{z}"] = adv[:, mask].sum(1).cpu().numpy()
                zone_cols[f"tf_std_z{z}"] = err["tf"][:, mask].std(1).cpu().numpy() if int(mask.sum()) > 1 else np.zeros(B)
                for k, e in err.items():
                    zone_cols[f"{k}_sum_z{z}"] = e[:, mask].sum(1).cpu().numpy()

            res = {}
            for m in modes:
                hp = reconstruct(toks[m], b)
                mm = mm_pt(Fo, no, torch.fft.fft(hp, nfft), torch.linalg.vector_norm(hp, dim=1))
                rel = torch.from_numpy(np.unwrap((hp * ho.conj()).angle().cpu().numpy(), axis=1)).to(dev)
                res[m] = (mm.cpu().numpy(), (rel[ar, pk] - rel[:, 0]).cpu().numpy())
            th = theta.double().cpu().numpy()
            for j in range(B):
                idx = lo + j
                if idx < row0 or idx >= row1:
                    continue
                r = dict(idx=idx, q=th[j, 0], chi1z=th[j, 1], chi2z=th[j, 2])
                for m in modes:
                    r[f"mm_{m}"] = res[m][0][j]; r[f"dphi_peak_{m}"] = res[m][1][j]
                r.update({k: v[j] for k, v in zone_cols.items()})
                rows.append(r)
            print(f"  {min(hi, row1) - row0}/{row1 - row0}")

    d = pd.DataFrame(rows)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)

    print(f"\n{len(d)} waveforms, mismatch against the reference")
    print(f"{'':<32} {'median':>10} {'p90':>10} {'p99':>10} {'below 1e-3':>11} {'below 1e-4':>11} "
          f"{'|dphi| at peak':>15}")
    for m in modes:
        x = d[f"mm_{m}"]
        print(f"{LABEL[m]:<32} {x.median():>10.2e} {x.quantile(.9):>10.2e} {x.quantile(.99):>10.2e} "
              f"{100 * (x < 1e-3).mean():>10.1f}% {100 * (x < 1e-4).mean():>10.1f}% "
              f"{d[f'dphi_peak_{m}'].abs().median():>11.4f} rad")

    fl, tf = d.mm_floor.median(), d.mm_tf.median()
    print("\nwhat this says")
    print(f"  teacher-forced / floor (median of ratios): {(d.mm_tf / d.mm_floor).median():.1f}x"
          f"   -> room left by the network's per-patch error")
    if "free" in modes:
        ratio = (d.mm_free / d.mm_tf).median()
        print(f"  free-running / teacher-forced (median of ratios): {ratio:.1f}x"
              f"   -> what a perfect fix of the feedback could gain")
        print(f"  share of waveforms where free-running is worse than teacher-forced: "
              f"{100 * (d.mm_free > d.mm_tf).mean():.0f}%")
        print(f"  ladder of medians: floor {fl:.2e} -> teacher-forced {tf:.2e} -> free-running "
              f"{d.mm_free.median():.2e}")
    part = {k: d[f"mm_{k}"].median() for k in ("tf_dphi", "tf_amp", "tf_res")}
    worst = max(part, key=part.get)
    print(f"  largest single part of the teacher-forced error: {LABEL[worst].strip()} "
          f"({part[worst]:.2e}; floor {fl:.2e})")

    # where the phase error is made
    print("\nphase-advance error by time zone [rad]: median of |sum over the zone's tokens| (median of the signed sum)")
    head = f"{'zone [M from peak]':<22} {'tokens':>6} {'true advance':>13} {'teacher-forced':>22} {'scatter/token':>14}"
    print(head + (f" {'free-running':>22}" if "free" in modes else ""))
    for z, mask in zones:
        t0, t1 = a.t_start + a.dt * borders[z], a.t_start + a.dt * borders[z + 1]
        cell = lambda col: f"{d[col].abs().median():>10.4f} ({d[col].median():+.4f})"  # noqa: E731
        line = (f"{f'{t0:.0f} .. {t1:.0f}':<22} {int(mask.sum()):>6} {d[f'adv_z{z}'].median():>13.1f} "
                f"{cell(f'tf_sum_z{z}'):>22} {d[f'tf_std_z{z}'].median():>14.4f}")
        print(line + (f" {cell(f'free_sum_z{z}'):>22}" if "free" in modes else ""))
    print("->", out)


if __name__ == "__main__":
    main()
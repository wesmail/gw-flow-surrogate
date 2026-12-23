#!/usr/bin/env python
"""Why does the v2 scaling plot not fall with N?  No training; reads finished checkpoints.

The free-running mismatch mixes two errors of the predicted phase advance:

  scatter   random error per token; over n tokens it grows like sqrt(n)
  lean      systematic error per token, the same for all waveforms; it grows like n
            and wanders from one training run to the next

More data can only be expected to reduce what is learned from data.  This script
measures both parts for every scaling checkpoint, and then removes the lean:

  1. teacher-forced pass (true history) -> error of the phase advance of every token
  2. on the CALIBRATION rows 0..499: mean error per time zone ("zone", 4 numbers), or a
     quadratic function of (q, chi1z, chi2z) per zone ("theta", 4 x 10 numbers)
  3. free-running generation on the TEST rows 500..999, without and with that correction
     subtracted from every generated token (same noise in all cases)
  4. the same with a correction measured on FREE-RUNNING output ("own": mean error per zone,
     rows 0..499), because the bias with the model's own history can differ from the
     teacher-forced one

The corrected numbers are diagnostic; they do not replace the paper metric.
Calibration and test rows are disjoint.  fp32, 12 Euler steps, seed 1234 + batch, PCHIP:
the column ``free_all`` (rows 0..999) must reproduce results/scaling_v2/N*_seed*.csv.

    python scripts/scaling_diagnosis.py                       # models of run_scaling_v2.jobs()
    python scripts/scaling_diagnosis.py --ckpt 16000:1:path/to/avg_7_9.ckpt ...
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from datasets.datamodule import _collate_batch  # noqa: E402
from datasets.waveform_dataset import WaveformPatchDataset  # noqa: E402
from models.lightning_module import GWFlowSurrogateLit  # noqa: E402
from paper_figs.protocol_utils import checkpoint_layout  # noqa: E402


def basis(theta: torch.Tensor) -> torch.Tensor:
    """(B, 10): all monomials up to second order in the normalised parameters."""
    q, a, b = 2 * (theta[:, 0] - 1) / 7 - 1, theta[:, 1] / 0.8, theta[:, 2] / 0.8
    o = torch.ones_like(q)
    return torch.stack([o, q, a, b, q * q, a * a, b * b, q * a, q * b, a * b], 1)


def generate_corrected(model, feat0, theta, n_gen, n_steps, delta):
    """model.generate with ``delta`` (B, n_gen) subtracted from the phase advance of each new token.

    The corrected token is also what the model reads next."""
    head, orig, step = model.head, model.head.sample, [0]

    def sample(cond, dim, steps, temperature=1.0):
        x = orig(cond, dim, steps, temperature).clone()
        x[:, 1] -= delta[:, step[0]].to(x.dtype)
        step[0] += 1
        return x
    head.sample = sample
    try:
        return model.generate(feat0, theta, n_gen, n_steps=n_steps)[:, 0]
    finally:
        del head.sample                      # back to the class method
        assert step[0] == n_gen


def slope(n, y):
    """slope and standard error of log10(y) against log10(N), one point (geometric mean) per N"""
    g = pd.Series(np.log10(np.asarray(y, float))).groupby(np.asarray(n)).mean()
    x, v = np.log10(g.index.to_numpy(float)), g.to_numpy()
    if len(x) < 3:
        return float("nan"), float("nan")
    p = np.polyfit(x, v, 1); r = v - np.polyval(p, x)
    return p[0], np.sqrt((r ** 2).sum() / (len(x) - 2) / ((x - x.mean()) ** 2).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="*", default=None, help="N:seed:path (default: run_scaling_v2.jobs())")
    ap.add_argument("--manifest", default="data/n1000k/manifest.parquet")
    ap.add_argument("--norm-stats", default="data/n1000k/norm_stats.npz")
    ap.add_argument("--n-waveforms", type=int, default=1000)
    ap.add_argument("--n-calib", type=int, default=500)
    ap.add_argument("--n-steps", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--amp-mode", default="pchip")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/scaling_v2_diagnosis.csv")
    a = ap.parse_args()
    if a.ckpt:
        jobs = [(int(n), int(s), Path(p)) for n, s, p in (c.split(":", 2) for c in a.ckpt)]
    else:
        from run_scaling_v2 import jobs as _jobs
        jobs = _jobs()
    missing = [str(p) for _, _, p in jobs if not p.is_file()]
    if missing:
        raise SystemExit("missing checkpoints:\n  " + "\n  ".join(missing))
    dev, bs = torch.device(a.device), a.batch_size

    ds = WaveformPatchDataset(a.manifest, split="test", patch_len=32, context_patches=1,
                              norm_stats_path=a.norm_stats, preload=False)
    n = min(a.n_waveforms, len(ds))
    # full batches, as in the headline evaluation (the noise depends on the batch)
    batches = [next(iter(DataLoader(Subset(ds, range(lo, min(lo + bs, n))), batch_size=bs, collate_fn=_collate_batch)))
               for lo in range(0, n, bs)]
    out, rows = Path(a.out), []
    out.parent.mkdir(parents=True, exist_ok=True)

    for N, seed, path in jobs:
        raw = torch.load(path, map_location="cpu", weights_only=False)
        data = Path(str((raw.get("datamodule_hyper_parameters") or {}).get("manifest_path", "not stored"))).name
        lit = GWFlowSurrogateLit.load_from_checkpoint(str(path), map_location=dev).eval().to(dev)
        lay = checkpoint_layout(lit, ds.n_time, a.amp_mode)
        if lay is None:
            raise SystemExit(f"{path}: uniform model; this script is for layout (v2) models")
        model, D, T = lit.model, lit.model.feat_dim, lay.n_tokens
        run = lay.run_of_token.to(dev)[1:T]                              # zone of every generated token
        sig = lay.dphi_std.to(dev)[run]                                  # normalised -> rad
        nz = int(run.max()) + 1
        nfft = 1 << int(np.ceil(np.log2(2 * lay.total)))

        def mismatch(feat, ho):
            hp = lay.waveform(feat.double())
            xc = torch.fft.ifft(torch.fft.fft(ho, nfft).conj() * torch.fft.fft(hp, nfft))
            return 1 - xc.abs().amax(1) / (torch.linalg.vector_norm(ho, dim=1) * torch.linalg.vector_norm(hp, dim=1))

        with torch.no_grad():
            err, prep = [], []
            for bi, batch in enumerate(batches):                         # 1. teacher-forced
                b = lit._patchify_batch({k: v.to(dev) for k, v in batch.items()})
                feat, theta = b["token_features"][:, :T], b["theta"]
                z, _ = model.encode(feat, theta)
                cond = (z[:, :T - 1] + model.horizon_emb.weight[0]).reshape(-1, z.shape[-1])
                torch.manual_seed(a.seed + bi)
                pred = model.head.sample(cond, D, a.n_steps, 1.0).view(-1, T - 1, D)
                err.append((pred[..., 1] - feat[:, 1:, 1]).double())     # normalised units
                la, ph = b["log_a_track"][:, 0, :lay.total].double(), b["phi_track"][:, 0, :lay.total].double()
                prep.append((feat[:, :1], theta, torch.exp(la) * torch.exp(-1j * (ph - ph[:, :1])),
                             feat[:, 1:, 1]))
            E, TH = torch.cat(err), torch.cat([p[1] for p in prep]).double()
            zone = torch.stack([E[:, run == k].mean(1) for k in range(nz)], 1)      # (n, zones), normalised
            cal = slice(0, a.n_calib)                                               # 2. fit on calibration rows
            const = zone[cal].mean(0)
            coef = torch.linalg.lstsq(basis(TH[cal]), zone[cal]).solution
            corr = {"zone": const.expand(n, nz)[:, run], "theta": (basis(TH) @ coef)[:, run]}

            mm = {}
            corr["free"] = torch.zeros(n, T - 1, device=dev)
            true, own = torch.cat([p[3] for p in prep]), []
            for k in ("free", "zone", "theta", "own"):                    # 3. and 4. free-running, same noise
                if k == "own":
                    F = torch.cat(own)[cal]                               # uncorrected free-running error
                    corr[k] = torch.stack([F[:, run == j].mean() for j in range(nz)])[run].expand(n, T - 1)
                mm[k] = []
                for bi, (f0, theta, ho, _) in enumerate(prep):
                    lo = bi * bs
                    torch.manual_seed(a.seed + bi)
                    g = generate_corrected(model, f0, theta, T - 1, a.n_steps, corr[k][lo:lo + len(theta)])
                    if k == "free":
                        own.append((g[..., 1] - true[lo:lo + len(theta)]).double())
                    mm[k].append(mismatch(torch.cat([f0, g], 1), ho))
        mm = {k: torch.cat(v).cpu().numpy() for k, v in mm.items()}
        e0 = E[:, run == 0] * sig[run == 0]                               # inspiral zone, rad
        t = slice(a.n_calib, n)
        r = dict(N=N, seed=seed, data=data, epoch=raw.get("epoch"),
                 free_all=np.median(mm["free"]),
                 free=np.median(mm["free"][t]), free_zone=np.median(mm["zone"][t]), free_theta=np.median(mm["theta"][t]),
                 below_1e3=np.mean(mm["free"][t] < 1e-3), below_1e3_theta=np.mean(mm["theta"][t] < 1e-3),
                 lean_rad=float(e0.sum(1).mean()),                         # signed, summed over the zone
                 lean_theta_rad=float(e0.sum(1).std()),                    # its spread over theta
                 scatter_rad=float(e0.std(1).median()),                    # per token
                 token_err=float(E.pow(2).mean().sqrt()))                  # rms over all tokens, normalised
        n0 = int((run == 0).sum())
        r["lean_over_walk"] = abs(r["lean_rad"]) / (r["scatter_rad"] * n0 ** 0.5)
        r["free_own"] = np.median(mm["own"][t])
        r["lean_free_rad"] = float((torch.cat(own)[:, run == 0] * sig[run == 0]).sum(1).mean())
        st = np.concatenate([getattr(lay, k).double().cpu().numpy() for k in
                             ("la_mean", "la_std", "dphi_mean", "dphi_std", "res_std")])
        r["layout_stats"] = hashlib.sha256(st.tobytes()).hexdigest()[:8]
        rows.append(r)
        pd.DataFrame(rows).to_csv(out, index=False)                       # keep partial results
        print(f"N={N:>8d} seed={seed}  trained on {data}  free {r['free']:.2e} -> zone {r['free_zone']:.2e} "
              f"-> theta {r['free_theta']:.2e} | own {r['free_own']:.2e} | lean {r['lean_rad']:+.3f} rad "
              f"(free-running {r['lean_free_rad']:+.3f}, over theta {r['lean_theta_rad']:.3f}), "
              f"scatter/token {r['scatter_rad']:.4f} rad, lean/walk {r['lean_over_walk']:.1f}, "
              f"layout stats {r['layout_stats']}", flush=True)
        del lit, model
    d = pd.DataFrame(rows)
    if d.layout_stats.nunique() > 1:
        print("\nWARNING: the models do NOT share the same layout statistics:",
              d.groupby("layout_stats").N.unique().to_dict())
    print("\ngeometric mean over seeds, and slope of log10(y) against log10(N)  (scaling law: clearly negative)")
    cols = ["free_all", "free", "free_zone", "free_theta", "free_own", "scatter_rad", "token_err", "lean_theta_rad"]
    g = d.groupby("N")[cols].agg(lambda v: float(np.exp(np.log(v).mean())))
    print(g.to_string(float_format=lambda v: f"{v:.2e}"))
    for c in cols:
        s, se = slope(d.N, d[c])
        within = np.sqrt(np.log10(d[c]).groupby(d.N).var().mean())
        small = d[d.N < 1_000_000]                                     # one pool only (the 1M models used another)
        s2, se2 = slope(small.N, small[c])
        print(f"  {c:<15s} slope {s:+.2f} +- {se:.2f}   without 1M {s2:+.2f} +- {se2:.2f}   seed scatter {within:.2f} dex")
    print("->", out)


if __name__ == "__main__":
    main()

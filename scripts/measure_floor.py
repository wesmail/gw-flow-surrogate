#!/usr/bin/env python
"""Error of the patch representation itself, for any patch layout. No model, no training.

True waveforms are cut into patches and decoded again; the mismatch against the
original is the "floor" below which no network using these tokens can go.
The floor is also split into its two parts:

  amplitude only   decoded amplitude with the TRUE phase
                   (one mean log-amplitude per patch, interpolated)
  phase only       decoded phase with the TRUE amplitude
                   (phase advance + in-patch residuals)

Two kinds of layout:

  uniform          every patch has the same length (--patch-lens); the token
                   stores one phase residual per sample, so the phase is exact.
  coarse + fine    long patches in the inspiral, patches of --fine samples from
                   --switch on (--coarse). Every token still holds --fine phase
                   values: a coarse patch stores them at a wider spacing and the
                   decoder interpolates. Optionally shorter patches around the
                   peak (--merger).

The "uniform 32" row reproduces the "true tokens (floor)" row of
scripts/eval_teacher_forced.py (same decoding, same mismatch).

    python scripts/measure_floor.py --manifest data/n1000k/manifest.parquet \\
        --norm-stats data/n1000k/norm_stats.npz --patch-lens 32 --coarse 128 256 512
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from torch.utils.data import DataLoader, Subset

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
from datasets.datamodule import _collate_batch  # noqa: E402
from datasets.waveform_dataset import WaveformPatchDataset  # noqa: E402
from models.amp_interp import _linear, _pchip  # noqa: E402


def build_edges(n_time: int, zones: list[tuple[int, int]]) -> np.ndarray:
    """Patch edges for ``zones = [(first sample, patch length), ...]``.

    A zone runs up to the next zone's first sample (the last one to the end).
    Each zone starts where the previous patch ended, so there are no gaps.
    """
    edges = [0]
    for i, (_, length) in enumerate(zones):
        stop = zones[i + 1][0] if i + 1 < len(zones) else n_time - 1
        while edges[-1] + length <= stop:
            edges.append(edges[-1] + length)
    return np.asarray(edges)


def decode(la: torch.Tensor, ph: torch.Tensor, edges: np.ndarray, n_values: int, amp_mode: str):
    """Tokens -> per-sample (log-amplitude, phase) for one layout. ``la``, ``ph``: (B, T) float64."""
    e = torch.as_tensor(edges, device=la.device)
    lengths, total = np.diff(edges), int(edges[-1])

    # amplitude: one mean per patch, interpolated between the patch centres, flat outside
    csum = torch.cat([torch.zeros_like(la[:, :1]), torch.cumsum(la, dim=1)], dim=1)
    means = (csum[:, e[1:]] - csum[:, e[:-1]]) / (e[1:] - e[:-1])
    centres = (e[:-1] + e[1:] - 1).double() / 2
    x = torch.arange(total, device=la.device, dtype=torch.float64)
    if amp_mode == "constant" or len(lengths) < 2:
        la_dec = means.repeat_interleave(torch.as_tensor(lengths, device=la.device), dim=1)
    else:
        la_dec = (_pchip if amp_mode == "pchip" else _linear)(means, centres, x.clamp(centres[0], centres[-1]))

    # phase: advance over the patch + residuals from the straight line (n_values of them per token)
    ph_np, ph_dec = ph.cpu().numpy(), np.empty((ph.shape[0], total))
    runs = np.flatnonzero(np.diff(lengths, prepend=0, append=0))      # stretches of equal patch length
    for first, last in zip(runs[:-1], runs[1:]):
        a, n, length = int(edges[first]), int(last - first), int(lengths[first])
        block = ph_np[:, a:a + n * length].reshape(-1, n, length)
        p0 = block[..., :1]
        dphi = (ph_np[:, a + length:a + n * length + 1:length] - block[..., 0])[..., None]
        s = np.arange(length) / length
        res = block - p0 - s * dphi
        if length > n_values:                                  # coarse patch: store every `step`-th value
            if length % n_values:
                raise ValueError(f"coarse patch length {length} must be a multiple of {n_values}")
            step = length // n_values
            knots = np.append(np.arange(0, length, step), length)
            stored = np.concatenate([res[..., ::step], np.zeros_like(res[..., :1])], axis=-1)
            res = CubicSpline(knots, stored, axis=-1)(np.arange(length))
        ph_dec[:, a:a + n * length] = (p0 + s * dphi + res).reshape(-1, n * length)
    return la_dec, torch.as_tensor(ph_dec, device=la.device), total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--norm-stats", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--first-row", type=int, default=0)
    ap.add_argument("--n-waveforms", type=int, default=1000)
    ap.add_argument("--patch-lens", type=int, nargs="+", default=[16, 32, 64], help="uniform layouts")
    ap.add_argument("--coarse", type=int, nargs="*", default=[], help="inspiral patch lengths of coarse+fine layouts")
    ap.add_argument("--fine", type=int, default=32, help="patch length after --switch = phase values per token")
    ap.add_argument("--switch", type=float, default=-500.0, help="fine patches start here [M from the peak]")
    ap.add_argument("--merger", type=int, default=0, help="shorter patch length around the peak (0 = off)")
    ap.add_argument("--merger-half-width", type=float, default=50.0, help="[M]")
    ap.add_argument("--t-start", type=float, default=-5000.0, help="time of the first sample [M]")
    ap.add_argument("--dt", type=float, default=0.5, help="sample spacing [M]")
    ap.add_argument("--amp-mode", default="pchip", choices=("constant", "linear", "pchip"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    dev = torch.device(a.device)
    ds = WaveformPatchDataset(a.manifest, split=a.split, patch_len=a.fine, context_patches=1,
                              norm_stats_path=a.norm_stats, preload=False)
    row1 = min(len(ds), a.first_row + a.n_waveforms)
    loader = DataLoader(Subset(ds, range(a.first_row, row1)), batch_size=a.batch_size,
                        collate_fn=_collate_batch, shuffle=False)
    index = lambda t: int(round((t - a.t_start) / a.dt))  # noqa: E731

    layouts = {f"uniform {P}": (build_edges(ds.n_time, [(0, P)]), P) for P in a.patch_lens}
    for C in a.coarse:
        zones, name = [(0, C), (index(a.switch), a.fine)], f"coarse {C}, fine {a.fine}"
        layouts[name] = (build_edges(ds.n_time, zones), a.fine)
        if a.merger:
            zones += [(index(-a.merger_half_width), a.merger), (index(a.merger_half_width), a.fine)]
            layouts[f"{name}, merger {a.merger}"] = (build_edges(ds.n_time, zones), a.fine)
    res = {name: dict(both=[], amp=[], phase=[]) for name in layouts}

    def mm_pt(h1, h2):
        nfft = 1 << int(np.ceil(np.log2(2 * h1.shape[1])))
        xc = torch.fft.ifft(torch.fft.fft(h1, nfft).conj() * torch.fft.fft(h2, nfft))
        return 1 - xc.abs().amax(dim=1) / (torch.linalg.vector_norm(h1, dim=1) * torch.linalg.vector_norm(h2, dim=1))

    wave = lambda amp, phase: torch.exp(amp) * torch.exp(-1j * phase)  # noqa: E731
    with torch.no_grad():
        for batch in loader:
            la = batch["log_a_track"][:, 0].to(dev).double()
            ph = batch["phi_track"][:, 0].to(dev).double(); ph = ph - ph[:, :1]
            for name, (edges, n_values) in layouts.items():
                la_dec, ph_dec, total = decode(la, ph, edges, n_values, a.amp_mode)
                la_o, ph_o = la[:, :total], ph[:, :total]
                ho = wave(la_o, ph_o)
                res[name]["both"].append(mm_pt(ho, wave(la_dec, ph_dec)).cpu())
                res[name]["amp"].append(mm_pt(ho, wave(la_dec, ph_o)).cpu())
                res[name]["phase"].append(mm_pt(ho, wave(la_o, ph_dec)).cpu())

    q = lambda x, p: float(torch.quantile(x, p))  # noqa: E731
    width = max(len(n) for n in layouts) + 1
    print(f"rows {a.first_row}..{row1 - 1} of split {a.split!r}; {ds.n_time} samples; amp={a.amp_mode}")
    print(f"{'layout':<{width}} {'steps':>6} {'fine from [M]':>14} {'floor median':>13} {'p90':>10} "
          f"{'amplitude only':>15} {'phase only':>11}")
    for name, (edges, _) in layouts.items():
        r = {k: torch.cat(v).clamp_min(0) for k, v in res[name].items()}
        lengths = np.diff(edges)
        change = edges[:-1][lengths != lengths[0]]
        fine_from = f"{a.t_start + a.dt * change[0]:.0f}" if len(change) else "-"
        print(f"{name:<{width}} {len(lengths):>6} {fine_from:>14} {q(r['both'], .5):>13.2e} {q(r['both'], .9):>10.2e} "
              f"{q(r['amp'], .5):>15.2e} {q(r['phase'], .5):>11.2e}")


if __name__ == "__main__":
    main()

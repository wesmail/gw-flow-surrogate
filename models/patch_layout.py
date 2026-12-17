"""Patch layouts with patches of DIFFERENT length (coarse inspiral, fine merger).

Why
---
The flagship cuts every waveform into 320 equal patches of 32 samples.  Two
measurements (scripts/measure_floor.py) showed that this is wasteful and, at the
merger, too coarse:

* the inspiral phase is so smooth that a patch 8 times longer loses nothing;
* the whole error of the representation sits at the amplitude peak, and shorter
  patches there remove it.

A layout is a list of *runs* ``(patch length in samples, number of patches)``,
in time order.  Example (82 tokens instead of 320)::

    [[256, 35], [32, 29], [16, 13], [32, 5]]
      inspiral   late      merger    ringdown

What a token holds (same size for every patch length, so the network is unchanged)
---------------------------------------------------------------------------------
``[log-amplitude, phase advance, K phase residuals]`` with ``K = n_values`` (32):

* log-amplitude : mean of log A over the patch;
* phase advance : phase at the end of the patch minus phase at its start;
* residuals     : phase minus the straight line between start and end, taken at
                  K equally spaced positions ``start + j * length / K``:
                    - length == K : one value per sample (as in the flagship);
                    - length  > K : every (length/K)-th sample; the decoder
                                    fills the gaps with a cubic spline;
                    - length  < K : positions fall on samples and half-way
                                    between them (linear interpolation); the
                                    decoder reads the on-sample slots.

Normalisation
-------------
Phase advance and residuals have very different sizes in a 256-sample and a
16-sample patch, so every run has its own statistics (mean/std of log-amplitude
and of phase advance, std of the residuals).  They are computed once from
training data (scripts/make_layout_stats.py) and stored as buffers, i.e. INSIDE
every checkpoint: evaluating a checkpoint needs no separate statistics file.

This class is the only place that turns waveforms into tokens (``encode``) and
tokens back into waveforms (``decode``) for such layouts; training, validation
and every evaluation script call it, so they cannot disagree.
The uniform flagship layout does NOT go through this class (its code path is
untouched), so flagship results cannot change.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from torch import nn

from models.amp_interp import AMP_MODES, _linear, _pchip

_STAT_NAMES = ("la_mean", "la_std", "dphi_mean", "dphi_std", "res_std")


class PatchLayout(nn.Module):
  """Tokeniser/detokeniser for one layout.  Shapes: B waveforms, n tokens, K = n_values."""

  def __init__(self, runs, n_values: int = 32, amp_mode: str = "pchip") -> None:
    super().__init__()
    runs = [(int(length), int(count)) for length, count in runs]
    K = int(n_values)
    if not runs or any(length < 1 or count < 1 for length, count in runs):
      raise ValueError(f"runs must be (patch length >= 1, count >= 1) pairs, got {runs}")
    for length, _ in runs:
      # a token has K residual slots: the patch length must divide K or be a multiple of it
      if length % K and K % length:
        raise ValueError(f"patch length {length} must divide n_values={K} or be a multiple of it")
    if amp_mode not in AMP_MODES:
      raise ValueError(f"amp_mode must be one of {AMP_MODES}, got {amp_mode!r}")
    self.runs, self.n_values, self.amp_mode = runs, K, amp_mode

    lengths = np.concatenate([np.full(count, length) for length, count in runs])   # (n,)
    edges = np.concatenate([[0], np.cumsum(lengths)])                              # (n+1,) first sample of each patch
    run_of_token = np.concatenate([np.full(count, r) for r, (_, count) in enumerate(runs)])
    # token slices and first samples of the runs (plain Python: used in loops over the few runs)
    counts = [count for _, count in runs]
    self._tok0 = [int(v) for v in np.concatenate([[0], np.cumsum(counts)])]
    self._smp0 = [int(edges[t]) for t in self._tok0[:-1]]

    # where the K residual slots of every token sit on the sample axis (may be half-integers)
    pos = edges[:-1, None] + np.arange(K)[None, :] * lengths[:, None] / K          # (n, K)
    slot_lo = np.floor(pos).astype(np.int64)
    slot_frac = pos - slot_lo                                                      # 0 or 0.5
    self._fractional = bool(slot_frac.any())

    # index tables: rebuilt from `runs`, so not saved in checkpoints (persistent=False)
    reg = lambda name, value: self.register_buffer(name, torch.as_tensor(value), persistent=False)  # noqa: E731
    reg("edges", edges.astype(np.int64))
    reg("lengths", lengths.astype(np.int64))
    reg("run_of_token", run_of_token.astype(np.int64))
    reg("centres", (edges[:-1] + edges[1:] - 1) / 2.0)        # patch centres on the sample axis (float64)
    reg("slot_lo", slot_lo)
    reg("slot_frac", slot_frac)
    reg("slot_s", np.arange(K) / K)                           # in-patch position of slot j as a fraction

    # coarse runs: the cubic spline through the K stored values (+ the patch end, where the
    # residual is 0 by construction) is a LINEAR map to the per-sample residuals, so it is
    # one fixed matrix per run: samples = [stored, 0] @ M^T.  Same spline as measure_floor.py.
    for r, (length, _) in enumerate(runs):
      if length > K:
        knots = np.append(np.arange(0, length, length // K), length)               # K+1 knots
        reg(f"spline_{r}", CubicSpline(knots, np.eye(K + 1), axis=0)(np.arange(length)))   # (length, K+1)

    # per-run normalisation statistics: saved in checkpoints (persistent=True)
    for name in _STAT_NAMES:
      fill = 1.0 if name.endswith("std") else 0.0
      self.register_buffer(name, torch.full((len(runs),), fill, dtype=torch.float64))
    self.register_buffer("stats_ready", torch.tensor(False))

  # ------------------------------------------------------------------ #
  # Sizes                                                               #
  # ------------------------------------------------------------------ #
  @property
  def n_tokens(self) -> int:
    return self._tok0[-1]

  @property
  def total(self) -> int:
    """Number of samples covered; a waveform needs at least ``total + 1`` samples."""
    return int(self.edges[-1])

  def describe(self) -> str:
    runs = ", ".join(f"{count} x {length}" for length, count in self.runs)
    return f"{self.n_tokens} tokens over {self.total} samples ({runs}); {self.n_values} phase values per token"

  # ------------------------------------------------------------------ #
  # Normalisation statistics                                            #
  # ------------------------------------------------------------------ #
  def set_stats(self, stats: dict) -> None:
    """Install per-run statistics (arrays of length n_runs) and mark the layout ready."""
    for name in _STAT_NAMES:
      value = torch.as_tensor(np.asarray(stats[name], dtype=np.float64))
      if value.shape != getattr(self, name).shape:
        raise ValueError(f"{name}: expected {tuple(getattr(self, name).shape)} values, got {tuple(value.shape)}")
      if name.endswith("std") and not bool((value > 0).all()):
        raise ValueError(f"{name} must be positive, got {value.tolist()}")
      getattr(self, name).copy_(value)
    self.stats_ready.fill_(True)

  def load_stats(self, path: str | Path) -> None:
    """Read the file written by scripts/make_layout_stats.py (checks that the layout matches)."""
    data = np.load(path)
    if [tuple(int(v) for v in run) for run in data["runs"]] != self.runs or int(data["n_values"]) != self.n_values:
      raise ValueError(f"{path} was made for another layout: {data['runs'].tolist()}, n_values {int(data['n_values'])}")
    self.set_stats({name: data[name] for name in _STAT_NAMES})

  # ------------------------------------------------------------------ #
  # Waveform -> tokens                                                  #
  # ------------------------------------------------------------------ #
  def raw_features(self, log_a: torch.Tensor, phi: torch.Tensor):
    """Un-normalised token content from tracks ``(B, T)``.

    Returns log-amplitude ``(B, n)``, phase advance ``(B, n)`` [rad] and
    residuals ``(B, n, K)`` [rad].  No Python loop over patches: a mean per run
    and three index look-ups.
    """
    if log_a.ndim != 2 or log_a.shape[-1] <= self.total:
      raise ValueError(f"tracks must be (B, T) with T > {self.total}, got {tuple(log_a.shape)}")
    # mean log-amplitude per patch, run by run (a run is a block of equal patches -> reshape + mean)
    la = torch.cat([log_a[:, a:a + count * length].reshape(-1, count, length).mean(-1)
                    for (length, count), a in zip(self.runs, self._smp0)], dim=1)
    start = phi[:, self.edges[:-1]]                            # phase at the first sample of each patch
    dphi = phi[:, self.edges[1:]] - start                      # phase advance over the patch
    p = phi[:, self.slot_lo]                                   # (B, n, K) phase at the residual slots
    if self._fractional:                                       # half-way slots of the short patches
      p = torch.lerp(p, phi[:, self.slot_lo + 1], self.slot_frac.to(phi.dtype))
    res = p - start[..., None] - self.slot_s.to(phi.dtype) * dphi[..., None]   # minus the straight line
    return la, dphi, res

  def encode(self, log_a: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Tracks ``(B, T)`` -> normalised token features ``(B, n, 2 + K)``."""
    la, dphi, res = self.raw_features(log_a, phi)
    r, t = self.run_of_token, la.dtype
    la = (la - self.la_mean[r].to(t)) / self.la_std[r].to(t)
    dphi = (dphi - self.dphi_mean[r].to(t)) / self.dphi_std[r].to(t)
    res = res / self.res_std[r].to(t)[:, None]
    return torch.cat([la[..., None], dphi[..., None], res], dim=-1)

  # ------------------------------------------------------------------ #
  # Tokens -> waveform                                                  #
  # ------------------------------------------------------------------ #
  def decode(self, feat: torch.Tensor):
    """Normalised features ``(B, n, 2 + K)`` -> per-sample ``(log A, phase)``, each ``(B, total)``.

    Works in the dtype of ``feat`` (evaluation passes float64).  The phase of
    the first sample is 0, as in the flagship decoder.
    """
    if feat.ndim != 3 or feat.shape[1:] != (self.n_tokens, 2 + self.n_values):
      raise ValueError(f"features must be (B, {self.n_tokens}, {2 + self.n_values}), got {tuple(feat.shape)}")
    # Training runs under bf16 autocast, which would silently do the spline product below in
    # 16-bit precision (validation monitor only).  Decoding always uses the dtype of `feat`.
    with torch.autocast(device_type=feat.device.type, enabled=False):
      return self._decode(feat)

  def _decode(self, feat: torch.Tensor):
    r, t, K = self.run_of_token, feat.dtype, self.n_values
    la = feat[..., 0] * self.la_std[r].to(t) + self.la_mean[r].to(t)              # (B, n)
    dphi = feat[..., 1] * self.dphi_std[r].to(t) + self.dphi_mean[r].to(t)        # (B, n) [rad]
    res = feat[..., 2:] * self.res_std[r].to(t)[:, None]                           # (B, n, K) [rad]

    # amplitude: one value per patch at the patch centre, interpolated, flat outside the centres
    if self.amp_mode == "constant" or self.n_tokens < 2:
      la_t = la.repeat_interleave(self.lengths, dim=1)
    else:
      c = self.centres.to(t)
      x = torch.arange(self.total, device=feat.device, dtype=t).clamp(c[0], c[-1])
      la_t = (_pchip if self.amp_mode == "pchip" else _linear)(la, c, x)

    # phase: start of each patch (sum of the earlier advances) + straight line + residual
    start = torch.cumsum(dphi, dim=1) - dphi
    parts = []
    for i, (length, count) in enumerate(self.runs):
      tok = slice(self._tok0[i], self._tok0[i + 1])
      stored = res[:, tok]                                     # (B, count, K)
      if length == K:                                          # one value per sample
        per_sample = stored
      elif length < K:                                         # short patch: on-sample slots only
        per_sample = stored[..., ::K // length]
      else:                                                    # coarse patch: fixed spline matrix
        knots = torch.cat([stored, torch.zeros_like(stored[..., :1])], dim=-1)    # residual is 0 at the patch end
        per_sample = knots @ getattr(self, f"spline_{i}").to(t).T                 # (B, count, length)
      s = torch.arange(length, device=feat.device, dtype=t) / length
      parts.append((start[:, tok, None] + s * dphi[:, tok, None] + per_sample).reshape(feat.shape[0], -1))
    return la_t, torch.cat(parts, dim=1)

  def waveform(self, feat: torch.Tensor) -> torch.Tensor:
    """h = A exp(-i phase) at sample resolution, ``(B, total)`` complex."""
    la, phase = self.decode(feat)
    return torch.exp(la) * torch.exp(-1j * phase)

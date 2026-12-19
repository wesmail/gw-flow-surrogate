"""theta -> first patch (normalised token features), so generation needs no reference waveform.

The autoregressive model is started from its first token: 16 M of the waveform
for the uniform flagship (one 32-sample patch), 128 M for a variable-length
layout such as the 82-token v2 model (one 256-sample patch). Until now that token
came from NRHybSur3dq8 itself; this small network replaces it. The first token
is a smooth function of theta = (q, chi1z, chi2z) deep in the inspiral, so a
plain MLP is enough.

A network belongs to one token format: it predicts the normalised features of
ONE layout (its patch length and its normalisation). ``check_first_patch`` stops
a network fitted for the uniform layout from being used with a layout model and
the other way round.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.surrogate import normalize_theta


class FirstPatchNet(nn.Module):
  def __init__(self, feat_dim: int, width: int = 256, depth: int = 3):
    super().__init__()
    layers, d = [], 3
    for _ in range(depth):
      layers += [nn.Linear(d, width), nn.SiLU()]
      d = width
    self.mlp = nn.Sequential(*layers, nn.Linear(d, feat_dim))
    self.register_buffer("y_mean", torch.zeros(feat_dim))
    self.register_buffer("y_std", torch.ones(feat_dim))
    self.feat_dim, self.width, self.depth = feat_dim, width, depth

  def forward(self, theta: torch.Tensor) -> torch.Tensor:
    """theta (B, 3) in physical units -> (B, 1, feat_dim), same space as `token_features`."""
    y = self.mlp(normalize_theta(theta.float())) * self.y_std + self.y_mean
    return y[:, None]


def save_first_patch(net: FirstPatchNet, path: str, **meta) -> None:
  torch.save({"state_dict": net.state_dict(), "feat_dim": net.feat_dim, "width": net.width,
              "depth": net.depth, "meta": meta}, path)


def load_first_patch(path: str, device="cpu") -> FirstPatchNet:
  ck = torch.load(path, map_location=device, weights_only=False)
  net = FirstPatchNet(ck["feat_dim"], ck["width"], ck["depth"])
  net.load_state_dict(ck["state_dict"])
  net.meta = dict(ck.get("meta") or {})
  return net.eval().to(device)


def layout_key(lit) -> list | None:
  """The token format of a model: its layout runs, or None for the uniform flagship."""
  layout = getattr(lit, "layout", None)
  return None if layout is None else [list(r) for r in layout.runs]


def check_first_patch(net: FirstPatchNet, lit) -> None:
  """Raise if ``net`` was fitted for another token format than the model ``lit``.

  Files written before layouts existed have no ``layout`` entry: they are uniform.
  Two layout models with the same runs can still differ in their per-zone
  statistics, so those are compared as well (stored at fit time).
  """
  meta = getattr(net, "meta", {}) or {}
  want, have = layout_key(lit), meta.get("layout")
  if want != have:
    fmt = lambda k: "the uniform 32-sample layout" if k is None else f"layout {k}"  # noqa: E731
    raise ValueError(f"first-patch network was fitted for {fmt(have)}, but this model uses {fmt(want)}; "
                     "fit one for this model with scripts/first_patch_tool.py fit")
  if net.feat_dim != int(lit.model.feat_dim):
    raise ValueError(f"first-patch network predicts {net.feat_dim} features, the model uses {lit.model.feat_dim}")
  if want is not None and "zone0_stats" in meta:
    lay = lit.layout
    now = [float(lay.la_mean[0]), float(lay.la_std[0]), float(lay.dphi_mean[0]),
           float(lay.dphi_std[0]), float(lay.res_std[0])]
    if any(abs(a - b) > 1e-9 * max(1.0, abs(b)) for a, b in zip(now, meta["zone0_stats"])):
      raise ValueError("first-patch network was fitted with other first-zone statistics than this "
                       f"model has ({meta['zone0_stats']} vs {now}); refit it for this checkpoint")

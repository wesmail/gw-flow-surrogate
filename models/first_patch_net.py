"""theta -> first patch (normalised token features), so generation needs no reference waveform.

The autoregressive model is started from the first 16 M of the waveform. Until
now that patch came from NRHybSur3dq8 itself; this small network replaces it.
The first patch is a smooth function of theta = (q, chi1z, chi2z) deep in the
inspiral, so a plain MLP is enough.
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
  return net.eval().to(device)

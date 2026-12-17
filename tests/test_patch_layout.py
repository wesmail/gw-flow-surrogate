"""Variable-length patch layouts: tokens <-> waveform, statistics, training hooks."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from datasets.patchify import patchify_tracks_batched
from models.lightning_module import GWFlowSurrogateLit
from models.patch_layout import PatchLayout

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import measure_floor  # noqa: E402  (independent SciPy reference for the decoder)

K = 32
DEV = [[256, 35], [32, 29], [16, 13], [32, 5]]          # the layout of configs/layout82_overrides.yaml
SMALL = [[64, 2], [32, 3], [16, 4], [32, 1]]            # same kinds of run, 320 samples
KW = dict(d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, head_width=32, head_depth=1, patch_len=K)


def _tracks(n_time: int, batch: int = 3, dtype=torch.float64):
    """Smooth chirp-like log-amplitude and phase tracks (B, T)."""
    t = torch.linspace(0, 1, n_time, dtype=torch.float64)
    scale = torch.linspace(0.8, 1.2, batch, dtype=torch.float64)[:, None]
    phase = 300 * scale * (1 - (1 - 0.97 * t) ** 0.625)
    log_a = -0.25 * torch.log(1 - 0.97 * t) * scale
    return log_a.to(dtype), (phase - phase[:, :1]).to(dtype)


def test_sizes_of_the_dev_layout():
    lay = PatchLayout(DEV, n_values=K)
    assert lay.n_tokens == 82 and lay.total == 10256
    assert lay.edges[35] == 8960 and lay.edges[64] == 9888 and lay.edges[77] == 10096


def test_uniform_layout_equals_flagship_patchify():
    """With one run of 32-sample patches the new code must give the flagship tokens."""
    lay = PatchLayout([[32, 10]], n_values=K)
    la, ph = _tracks(32 * 10 + 1, dtype=torch.float32)   # float32, as in training
    old = patchify_tracks_batched(la[:, None], ph[:, None], K)
    new_la, new_dphi, new_res = lay.raw_features(la, ph)
    assert torch.allclose(new_la, old["log_a"][..., 0], atol=1e-6)
    assert torch.equal(new_dphi, old["delta_phi"][..., 0])
    assert torch.allclose(new_res, old["phi_residual"][:, :, 0], atol=1e-5)
    la, ph = _tracks(32 * 10 + 1)                        # float64, as in evaluation
    _, phase = lay.decode(lay.encode(la, ph))            # phase is exact for 32-sample patches
    assert torch.allclose(phase, ph[:, :320], atol=1e-10)


def test_round_trip_on_the_dev_layout():
    la, ph = _tracks(10261)
    lay = PatchLayout(DEV, n_values=K)
    la_dec, ph_dec = lay.decode(lay.encode(la, ph))
    err = (ph_dec - ph[:, :lay.total]).abs()
    assert err.max() < 1e-6                              # coarse patches: spline through 32 values
    assert err[:, 8960:].max() < 1e-9                    # 32- and 16-sample patches: exact
    assert (la_dec - la[:, :lay.total]).abs().max() < 0.05


def test_decoder_matches_the_scipy_reference():
    """PatchLayout.decode (one matrix per run) == measure_floor.decode (SciPy spline per patch)."""
    la, ph = _tracks(10261)
    lay = PatchLayout(DEV, n_values=K)
    la_dec, ph_dec = lay.decode(lay.encode(la, ph))
    ref_la, ref_ph, total = measure_floor.decode(la, ph, lay.edges.numpy(), K, "pchip")
    assert total == lay.total
    assert torch.allclose(ph_dec, ref_ph, atol=1e-9)
    assert torch.allclose(la_dec, ref_la, atol=1e-12)


def test_short_patches_store_samples_and_midpoints():
    la, ph = _tracks(321)
    lay = PatchLayout(SMALL, n_values=K)
    _, _, res = lay.raw_features(la, ph)
    tok = 5                                              # first 16-sample patch
    a = int(lay.edges[tok]); dphi = ph[:, a + 16] - ph[:, a]
    on_sample = ph[:, a:a + 16] - ph[:, a:a + 1] - torch.arange(16) / 16 * dphi[:, None]
    assert torch.allclose(res[:, tok, ::2], on_sample, atol=1e-12)                 # even slots: the samples
    nxt = torch.cat([on_sample[:, 1:], torch.zeros(3, 1, dtype=torch.float64)], 1)  # residual is 0 at the patch end
    assert torch.allclose(res[:, tok, 1::2], (on_sample + nxt) / 2, atol=1e-12)    # odd slots: half-way


def test_statistics_normalise_every_run_and_travel_with_the_state():
    la, ph = _tracks(321, batch=16)
    lay = PatchLayout(SMALL, n_values=K)
    raw_la, raw_dphi, raw_res = lay.raw_features(la, ph)
    run = lay.run_of_token
    stats = {k: np.zeros(4) for k in ("la_mean", "la_std", "dphi_mean", "dphi_std", "res_std")}
    for r in range(4):
        m = run == r
        stats["la_mean"][r], stats["la_std"][r] = raw_la[:, m].mean(), raw_la[:, m].std()
        stats["dphi_mean"][r], stats["dphi_std"][r] = raw_dphi[:, m].mean(), raw_dphi[:, m].std()
        stats["res_std"][r] = raw_res[:, m].pow(2).mean().sqrt()
    assert not bool(lay.stats_ready)
    lay.set_stats(stats)
    feat = lay.encode(la, ph)
    for r in range(4):
        m = run == r
        assert abs(feat[:, m, 0].mean()) < 1e-9 and abs(feat[:, m, 1].mean()) < 1e-9
        assert abs(feat[:, m, 1].std() - 1) < 0.05 and abs(feat[:, m, 2:].pow(2).mean().sqrt() - 1) < 1e-9
    _, phase = lay.decode(feat)                          # normalisation is undone exactly
    assert (phase - ph[:, :lay.total]).abs()[:, 128:].max() < 1e-9

    other = PatchLayout(SMALL, n_values=K)
    other.load_state_dict(lay.state_dict())              # what a checkpoint does
    assert bool(other.stats_ready) and torch.equal(other.dphi_std, lay.dphi_std)
    with pytest.raises(ValueError):
        lay.set_stats({**stats, "res_std": np.zeros(4)})  # a zero std would divide by zero


def test_bad_layouts_are_refused():
    with pytest.raises(ValueError):
        PatchLayout([[48, 4]], n_values=K)               # 48 neither divides 32 nor is a multiple
    with pytest.raises(ValueError):
        PatchLayout([[64, 2]], n_values=K).raw_features(*_tracks(128))   # needs 129 samples


def _batch(n_time=321, batch=4):
    la, ph = _tracks(n_time, batch, torch.float32)
    return {"log_a_track": la[:, None], "phi_track": ph[:, None], "theta": torch.rand(batch, 3) + 1.0,
            "context_patches": torch.ones(batch, dtype=torch.long)}


def test_training_module_with_a_layout():
    lit = GWFlowSurrogateLit(**KW, patch_layout=SMALL, amp_mode="pchip", rollout_n_waveforms=2,
                             n_sampling_steps=2, num_horizons=2)
    lit.log = lambda *a, **k: None
    with pytest.raises(RuntimeError):                    # statistics missing: training must not start
        lit.on_fit_start()
    lit.layout.set_stats(dict(la_mean=np.zeros(4), la_std=np.ones(4), dphi_mean=np.zeros(4),
                              dphi_std=np.full(4, 5.0), res_std=np.full(4, 0.1)))
    lit.on_fit_start()
    b = lit._patchify_batch(_batch())
    assert b["token_features"].shape == (4, 10, 2 + K)
    loss = lit._flow_loss(b, "train")
    loss.backward()
    assert torch.isfinite(loss)
    mm = lit._rollout_mismatch(_batch())
    assert torch.isfinite(mm) and 0 <= float(mm) <= 1
    # a checkpoint of this model carries the statistics; a flagship model has no layout at all
    assert "layout.dphi_std" in lit.state_dict()
    flagship = GWFlowSurrogateLit(**KW)
    assert flagship.layout is None and not any(k.startswith("layout") for k in flagship.state_dict())

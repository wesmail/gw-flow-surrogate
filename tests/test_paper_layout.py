"""Paper scripts on a variable-length layout checkpoint (models/patch_layout.py).

The paper scripts used to rebuild waveforms with the uniform 32-sample decoder
only.  On a layout checkpoint that gives a wrong waveform without any error.
These tests check, on a tiny synthetic data set (CPU, seconds):

* the shared helpers (token edges, context fraction in time, refusal);
* ``fig_context_fraction.py eval`` (Table 1) end to end: the floor it reports
  is the layout's own floor, not the uniform decoder's;
* ``fig_dephasing.py`` (Figure 4) regenerates exactly the evaluated waveforms.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper_figs"))

from models.lightning_module import GWFlowSurrogateLit  # noqa: E402
from models.patch_layout import PatchLayout  # noqa: E402
from paper_figs.protocol_utils import (  # noqa: E402
    checkpoint_layout,
    mismatches,
    reconstruct_fp64,
    require_uniform,
    token_edges,
    tokens_at_fraction,
)

# Small layout with every kind of run: coarse (64 > K), as-flagship (32), short (16).
LAYOUT = [[64, 4], [32, 8], [16, 4], [32, 2]]        # 18 tokens over 640 samples
KW = dict(d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, head_width=32, head_depth=1,
          patch_len=32, residual_scale=0.05, use_abs_time=False)


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    """Tiny chirp data set + an untrained layout checkpoint with its statistics."""
    import h5py
    import lightning
    from datasets.waveform_dataset import compute_norm_stats

    out = tmp_path_factory.mktemp("paper_layout")
    T = 24 * 32 + 1
    t = np.linspace(-1500.0, 60.0, T)
    rng = np.random.default_rng(0)
    n = 40
    theta = rng.uniform([1, -0.8, -0.8], [8, 0.8, 0.8], (n, 3)).astype(np.float32)
    la = np.empty((n, 1, T), np.float32)
    ph = np.empty((n, 1, T), np.float32)
    for i, (q, c1, c2) in enumerate(theta):
        w0 = 0.02 * (1.0 + 0.05 * q + 0.02 * c1)
        w = w0 * (1.0 + 0.0002 * np.maximum(t, -800.0))
        ph[i, 0] = np.cumsum(w) * (t[1] - t[0])
        la[i, 0] = np.log(1.0 + (0.3 + 0.05 * q) * np.exp(-(t / 80.0) ** 2)) - 2.0 + 0.01 * c2
    h5 = out / "waveforms_00000.h5"
    with h5py.File(h5, "w") as f:
        f["t"] = t
        f["log_a"] = la
        f["phi"] = ph
        f["theta"] = theta
        f["ref_phase"] = np.zeros(n, np.float32)
    man = out / "manifest.parquet"
    pd.DataFrame(dict(file_path=str(h5.resolve()), row_index=np.arange(n),
                      split=["train"] * 20 + ["val"] * 5 + ["test"] * 15,
                      q=theta[:, 0], chi1z=theta[:, 1], chi2z=theta[:, 2])).to_parquet(man)
    stats = out / "frozen_norm_stats.npz"
    compute_norm_stats(man, stats, 32, max_samples=0)

    torch.manual_seed(0)
    lit = GWFlowSurrogateLit(**KW, patch_layout=LAYOUT, amp_mode="pchip")
    # per-run statistics from the training rows (as scripts/make_layout_stats.py does)
    lay = lit.layout
    la_t, dp_t, res_t = lay.raw_features(torch.from_numpy(la[:20, 0]).double(), torch.from_numpy(ph[:20, 0]).double())
    r = lay.run_of_token.numpy()
    st = {k: np.zeros(len(LAYOUT)) for k in ("la_mean", "la_std", "dphi_mean", "dphi_std", "res_std")}
    for i in range(len(LAYOUT)):
        m = r == i
        st["la_mean"][i], st["la_std"][i] = la_t[:, m].mean(), max(la_t[:, m].std(), 1e-3)
        st["dphi_mean"][i], st["dphi_std"][i] = dp_t[:, m].mean(), max(dp_t[:, m].std(), 1e-3)
        st["res_std"][i] = max(res_t[:, m].std(), 1e-4)
    lay.set_stats(st)

    run = out / "run" / "seed42" / "checkpoints"
    run.mkdir(parents=True)
    ckpt = run / "last.ckpt"
    torch.save({"state_dict": lit.state_dict(), "hyper_parameters": dict(lit.hparams),
                "pytorch-lightning_version": lightning.__version__}, ckpt)
    (run.parent / "hparams.yaml").write_text(yaml.safe_dump({"norm_stats_path": str(stats)}))
    return dict(dir=out, manifest=man, stats=stats, ckpt=ckpt, T=T)


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #
def test_edges_and_fractions():
    uni = token_edges(None, 320, 32)
    assert uni[0] == 0 and uni[-1] == 10240 and len(uni) == 321
    for fr in (0.0, 0.25, 0.5, 0.75, 0.333):                # uniform: exactly the old round(fr * N)
        assert tokens_at_fraction(fr, uni, uniform=True) == int(round(fr * 320))

    lay = PatchLayout([[256, 35], [32, 29], [16, 13], [32, 5]])
    e = token_edges(lay, lay.n_tokens, 32)
    assert len(e) == 83 and e[-1] == 10256
    k = tokens_at_fraction(0.75, e, uniform=False)           # counted in time, not in tokens
    assert abs(e[k] - 0.75 * 10256) <= 128 and k != int(round(0.75 * 82))
    assert tokens_at_fraction(0.0, e, uniform=False) == 0


def test_layout_is_found_and_uniform_is_untouched(smoke):
    lit = GWFlowSurrogateLit.load_from_checkpoint(str(smoke["ckpt"]), map_location="cpu")
    lay = checkpoint_layout(lit, smoke["T"], "linear")
    assert lay is lit.layout and lay.amp_mode == "linear" and lay.n_tokens == 18
    with pytest.raises(SystemExit, match="uniform 32-sample layout only"):
        require_uniform(lit, "some_script.py", "Use another one.")
    with pytest.raises(RuntimeError, match="covers 640 samples"):
        checkpoint_layout(lit, 600, None)
    flagship = GWFlowSurrogateLit(**KW)
    assert checkpoint_layout(flagship, smoke["T"], "pchip") is None
    require_uniform(flagship, "some_script.py", "")          # no error


# --------------------------------------------------------------------------- #
# End to end                                                                  #
# --------------------------------------------------------------------------- #
def _run(args):
    p = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p.stdout


@pytest.fixture(scope="module")
def table1(smoke):
    out = smoke["dir"] / "cf.csv"
    _run(["paper_figs/fig_context_fraction.py", "eval", "--checkpoint", str(smoke["ckpt"]),
          "--manifest", str(smoke["manifest"]), "--norm-stats", str(smoke["stats"]),
          "--split", "test", "--n-waveforms", "6", "--fractions", "0", "0.5",
          "--n-steps", "2", "--amp-mode", "pchip", "--batch-size", "4",
          "--device", "cpu", "--out", str(out)])
    return out


def test_context_fraction_uses_the_layout(smoke, table1):
    df = pd.read_csv(table1)
    meta = json.loads(table1.with_suffix(".json").read_text())
    assert meta["patch_layout"] == LAYOUT and meta["n_patches"] == 18 and meta["n_samples"] == 640
    assert len(df) == 12 and np.isfinite(df.mm_pt_full).all()
    # 0.5 of the waveform = 320 samples = token 6 (4 x 64 + 2 x 32), not token 9 (half the tokens)
    assert sorted(df.context_patches.unique()) == [1, 6]
    assert meta["window_samples"] == [320, 640]

    # The floor in the CSV is the layout's own floor, computed here independently ...
    from datasets.datamodule import _collate_batch
    from datasets.waveform_dataset import WaveformPatchDataset
    lit = GWFlowSurrogateLit.load_from_checkpoint(str(smoke["ckpt"]), map_location="cpu")
    ds = WaveformPatchDataset(smoke["manifest"], split="test", patch_len=32, context_patches=1,
                              norm_stats_path=str(smoke["stats"]), preload=True)
    b = lit._patchify_batch(_collate_batch([ds[i] for i in range(4)]))
    la_o = b["log_a_track"][:, 0, :640].double(); ph_o = b["phi_track"][:, 0, :640].double()
    h_orig = torch.exp(la_o) * torch.exp(-1j * (ph_o - ph_o[:, :1]))
    h_lay = lit.layout.waveform(b["token_features"].double())
    _, _, floor_lay, _ = mismatches(h_orig[:, 320:], h_lay[:, 320:])
    got = df[(df.context_fraction == 0) & (df.idx < 4)].sort_values("idx").floor_pt_window.values
    np.testing.assert_allclose(got, floor_lay.numpy(), rtol=1e-6, atol=1e-14)
    # ... and the uniform decoder on the same tokens is not even close (the bug this fixes).
    #     (it reads 18 tokens as 18 x 32 = 576 samples, so compare on samples 320..575)
    h_uni = reconstruct_fp64(b["token_features"], b, 0.05, 32, amp_mode="pchip")
    _, _, floor_uni, _ = mismatches(h_orig[:, 320:576], h_uni[:, 320:576])
    _, _, floor_same, _ = mismatches(h_orig[:, 320:576], h_lay[:, 320:576])
    assert float(floor_uni.min()) > 100 * float(floor_same.max())


def test_headline_table_reads_the_csv(table1):
    out = _run(["scripts/headline_table.py", str(table1), "--first-heldout", "3", "--latex"])
    assert "held out (3)" in out and "tuning (3)" in out and "gauge-fixed M_gf" in out
    assert "[[64, 4], [32, 8], [16, 4], [32, 2]]" in out


def test_dephasing_regenerates_the_evaluated_waveforms(smoke, table1):
    name = "_pytest_layout_dephasing"
    try:
        out = _run(["paper_figs/fig_dephasing.py", "--checkpoint", str(smoke["ckpt"]),
                    "--manifest", str(smoke["manifest"]), "--norm-stats", str(smoke["stats"]),
                    "--eval-csv", str(table1), "--rows", "all", "--stride", "1",
                    "--device", "cpu", "--out", name])
        line = next(s for s in out.splitlines() if "largest relative mismatch difference" in s)
        assert float(line.split("difference")[1].split()[0]) < 1e-6
    finally:
        for ext in (".png", ".pdf", ".csv"):
            (ROOT / "paper_figs" / "out" / f"{name}{ext}").unlink(missing_ok=True)

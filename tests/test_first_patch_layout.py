"""First-patch network for a variable-length layout model (v2).

On the tiny synthetic layout checkpoint of test_paper_layout.py (CPU, seconds):

* ``first_patch_tool.py fit`` works on a layout model and the network remembers
  the layout and the first zone's statistics;
* ``first_patch_tool.py eval``: its "true first token" column reproduces the
  headline evaluation (fig_context_fraction.py, theta-only) row by row, so the
  learned/true comparison is made under the paper protocol;
* ``fig_context_fraction.py eval --first-patch`` (standalone Table 1) gives the
  same numbers as the "learned" column;
* a network is refused by a model with another token format;
* ``FMSource`` (PE) runs with the learned first token and calls no reference model.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_paper_layout import KW, LAYOUT, smoke, table1  # noqa: E402,F401  (fixtures)

from models.first_patch_net import FirstPatchNet, check_first_patch, load_first_patch, save_first_patch  # noqa: E402
from models.lightning_module import GWFlowSurrogateLit  # noqa: E402


def _run(args, ok=True):
    p = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    if ok:
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


@pytest.fixture(scope="module")
def net_path(smoke):
    out = smoke["dir"] / "first_patch_layout.pt"
    _run(["scripts/first_patch_tool.py", "fit", "--checkpoint", str(smoke["ckpt"]),
          "--manifest", str(smoke["manifest"]), "--norm-stats", str(smoke["stats"]),
          "--n-train", "20", "--n-val", "5", "--steps", "200", "--batch-size", "20",
          "--width", "32", "--depth", "2", "--device", "cpu", "--out", str(out)])
    return out


def test_fit_records_the_layout(smoke, net_path):
    net = load_first_patch(str(net_path))
    lit = GWFlowSurrogateLit.load_from_checkpoint(str(smoke["ckpt"]), map_location="cpu")
    assert net.meta["layout"] == LAYOUT and net.feat_dim == 34
    lay = lit.layout
    assert net.meta["zone0_stats"] == pytest.approx(
        [float(lay.la_mean[0]), float(lay.la_std[0]), float(lay.dphi_mean[0]),
         float(lay.dphi_std[0]), float(lay.res_std[0])])
    check_first_patch(net, lit)                                    # no error


def test_wrong_format_is_refused(smoke, net_path, tmp_path):
    lit = GWFlowSurrogateLit.load_from_checkpoint(str(smoke["ckpt"]), map_location="cpu")
    flagship = GWFlowSurrogateLit(**KW)
    # an old (uniform) network file has no "layout" entry
    old = tmp_path / "uniform.pt"
    save_first_patch(FirstPatchNet(34, 16, 1), str(old), n_train=1)
    with pytest.raises(ValueError, match="uniform 32-sample layout, but this model uses layout"):
        check_first_patch(load_first_patch(str(old)), lit)
    with pytest.raises(ValueError, match="this model uses the uniform"):
        check_first_patch(load_first_patch(str(net_path)), flagship)
    check_first_patch(load_first_patch(str(old)), flagship)       # uniform with uniform: fine
    # same runs, other first-zone statistics
    net = load_first_patch(str(net_path))
    net.meta["zone0_stats"] = [v * 1.01 for v in net.meta["zone0_stats"]]
    with pytest.raises(ValueError, match="first-zone statistics"):
        check_first_patch(net, lit)


@pytest.fixture(scope="module")
def fp_eval(smoke, net_path):
    out = smoke["dir"] / "fp_eval.csv"
    _run(["scripts/first_patch_tool.py", "eval", "--checkpoint", str(smoke["ckpt"]),
          "--first-patch", str(net_path), "--manifest", str(smoke["manifest"]),
          "--norm-stats", str(smoke["stats"]), "--n-waveforms", "8", "--n-steps", "2",
          "--batch-size", "4", "--amp-mode", "pchip", "--device", "cpu", "--out", str(out)])
    return pd.read_csv(out).sort_values("idx")


def test_true_column_is_the_headline_evaluation(table1, fp_eval):
    # The noise depends on the batch (seed rule: manual_seed(seed + batch index), one draw per
    # batch), so rows agree where both scripts use the same batches: here the first full batch
    # (rows 0-3; the headline run of the fixture has 6 rows, i.e. a partial second batch).
    # On the real runs (1000 tuning rows vs 5000 headline rows, batch 64) every batch agrees.
    head = pd.read_csv(table1)
    head = head[(head.context_fraction == 0) & (head.idx < 4)].sort_values("idx")
    mine = fp_eval[fp_eval.idx < 4]
    assert list(head.idx) == list(mine.idx) == list(range(4))
    np.testing.assert_allclose(mine.mm_true.values, head.mm_pt_full.values, rtol=1e-6, atol=1e-14)
    assert np.isfinite(fp_eval.mm_learned).all()


def test_standalone_table1_matches_learned_column(smoke, net_path, fp_eval):
    out = smoke["dir"] / "cf_learned.csv"
    _run(["paper_figs/fig_context_fraction.py", "eval", "--checkpoint", str(smoke["ckpt"]),
          "--manifest", str(smoke["manifest"]), "--norm-stats", str(smoke["stats"]),
          "--split", "test", "--n-waveforms", "8", "--fractions", "0",
          "--n-steps", "2", "--amp-mode", "pchip", "--batch-size", "4",
          "--first-patch", str(net_path), "--device", "cpu", "--out", str(out)])
    d = pd.read_csv(out).sort_values("idx")
    np.testing.assert_allclose(d.mm_pt_full.values, fp_eval.mm_learned.values, rtol=1e-6, atol=1e-14)
    meta = out.with_suffix(".json").read_text()
    assert str(net_path) in meta and "first_patch_sha256" in meta
    # the learned token only makes sense theta-only
    p = _run(["paper_figs/fig_context_fraction.py", "eval", "--checkpoint", str(smoke["ckpt"]),
              "--manifest", str(smoke["manifest"]), "--norm-stats", str(smoke["stats"]),
              "--split", "test", "--n-waveforms", "2", "--fractions", "0", "0.5", "--n-steps", "2",
              "--first-patch", str(net_path), "--device", "cpu", "--out", str(smoke["dir"] / "x.csv")],
             ok=False)
    assert p.returncode != 0 and "--fractions 0 only" in p.stderr


def test_pe_source_needs_no_reference_model(smoke, net_path, monkeypatch):
    pytest.importorskip("data_generation.generate")
    from pe.fm_waveform import FMSource
    fm = FMSource(str(smoke["ckpt"]), str(smoke["manifest"]), str(smoke["stats"]), device="cpu",
                  n_steps=2, first_patch=str(net_path))

    def boom(*a, **k):
        raise AssertionError("the reference model was called")
    monkeypatch.setattr(fm.nr, "records", boom)
    h = fm.h22([2.0, 5.0], [0.1, -0.3], [0.0, 0.4])
    assert h.shape == (2, 640) and np.isfinite(h).all()
    # deterministic: the same theta gives the same waveform, alone or in a batch
    h1 = fm.h22([5.0], [-0.3], [0.4])
    np.testing.assert_allclose(h1[0], h[1], rtol=1e-5, atol=1e-6)

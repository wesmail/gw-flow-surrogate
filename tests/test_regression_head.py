"""Regression-head mode: same head module, noise input removed, one pass per patch."""
import torch

from models.lightning_module import GWFlowSurrogateLit

P, N, B = 8, 12, 3
KW = dict(d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, head_width=32, head_depth=1,
          patch_len=P, use_abs_time=False)


def _batch():
    torch.manual_seed(0)
    return {"token_features": torch.randn(B, N, 2 + P), "theta": torch.rand(B, 3) + 1.0,
            "context_patches": torch.ones(B, dtype=torch.long)}


def test_same_parameters_as_flow():
    flow, reg = GWFlowSurrogateLit(**KW), GWFlowSurrogateLit(head_mode="regression", **KW)
    assert [n for n, _ in flow.named_parameters()] == [n for n, _ in reg.named_parameters()]
    assert sum(p.numel() for p in flow.parameters()) == sum(p.numel() for p in reg.parameters())
    assert not flow.model.head.deterministic and reg.model.head.deterministic


def test_loss_is_weighted_mse_and_trains():
    lit = GWFlowSurrogateLit(head_mode="regression", dphi_weight=30.0, la_weight=10.0, **KW)
    lit.log = lambda *a, **k: None
    b = _batch()
    l1, l2 = lit._flow_loss(b, "train"), lit._flow_loss(b, "train")
    assert torch.equal(l1, l2)                       # no noise, no random flow time
    opt = torch.optim.Adam(lit.parameters(), lr=3e-3)
    for _ in range(60):
        opt.zero_grad(); loss = lit._flow_loss(b, "train"); loss.backward(); opt.step()
    assert loss.item() < 0.7 * l1.item()      # targets are random noise: only check it descends


def test_generation_is_deterministic_and_ignores_sampler_knobs():
    lit = GWFlowSurrogateLit(head_mode="regression", **KW).eval()
    torch.nn.init.normal_(lit.model.head.out_proj.weight, std=0.1)   # non-trivial output
    b = _batch(); seed, th = b["token_features"][:, :1], b["theta"]
    a = lit.model.generate(seed, th, 6, n_steps=12, temperature=1.0)
    c = lit.model.generate(seed, th, 6, n_steps=3, temperature=0.3, mean_of=2)
    f = lit.model.generate_fast(seed, th, 6, n_steps=12)
    assert a.abs().max() > 0
    assert torch.allclose(a, c, atol=1e-6) and torch.allclose(a, f, atol=1e-5)


def test_one_head_pass_per_patch():
    calls = {"n": 0}
    for mode, expect in (("flow", 6 * 12), ("regression", 6)):
        lit = GWFlowSurrogateLit(head_mode=mode, **KW).eval()
        calls["n"] = 0
        lit.model.head.register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))
        b = _batch()
        lit.model.generate(b["token_features"][:, :1], b["theta"], 6, n_steps=12)
        assert calls["n"] == expect


def test_flow_mode_unchanged_by_default():
    lit = GWFlowSurrogateLit(**KW)
    lit.log = lambda *a, **k: None
    b = _batch()
    torch.manual_seed(1); l1 = lit._flow_loss(b, "train")
    torch.manual_seed(2); l2 = lit._flow_loss(b, "train")
    assert not torch.equal(l1, l2)                   # still stochastic flow matching

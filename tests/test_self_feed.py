"""Self-feed fine-tuning: own one-step predictions in the context, true tokens as targets."""
import pytest
import torch

from models.lightning_module import GWFlowSurrogateLit

P, N, B = 8, 12, 4
KW = dict(d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, head_width=32, head_depth=1,
          patch_len=P, use_abs_time=False)


def _batch(b=B):
    torch.manual_seed(0)
    return {"token_features": torch.randn(b, N, 2 + P), "theta": torch.rand(b, 3) + 1.0,
            "context_patches": torch.ones(b, dtype=torch.long)}


def _lit(**kw):
    lit = GWFlowSurrogateLit(**KW, **kw)
    lit.log = lambda *a, **k: None
    torch.nn.init.normal_(lit.model.head.out_proj.weight, std=0.1)   # non-trivial predictions
    return lit


def _encode_inputs(lit):
    seen = []
    orig = lit.model.encode
    lit.model.encode = lambda feat, theta, *a, **k: (seen.append(feat.clone()), orig(feat, theta, *a, **k))[1]
    return seen


def test_off_by_default_and_same_parameters():
    off, on = _lit(), _lit(self_feed_prob=0.5)
    assert off.hparams.self_feed_prob == 0.0
    assert [n for n, _ in off.named_parameters()] == [n for n, _ in on.named_parameters()]
    off._self_feed = lambda *a, **k: pytest.fail("self-feed must not run when the probability is 0")
    b = _batch()
    seen = _encode_inputs(off)
    off._flow_loss(b, "train")
    assert len(seen) == 1 and torch.equal(seen[0], b["token_features"])


def test_context_is_replaced_but_first_token_and_batch_are_not():
    lit = _lit(self_feed_prob=1.0)
    b = _batch(); true = b["token_features"].clone()
    seen = _encode_inputs(lit)
    lit._flow_loss(b, "train")
    assert len(seen) == 2                                   # prediction pass + training pass
    assert torch.equal(seen[0], true)                       # predictions come from the true history
    assert torch.equal(seen[1][:, 0], true[:, 0])           # first token is given at inference
    assert (seen[1][:, 1:] != true[:, 1:]).all()            # everything else is the model's own
    assert torch.equal(b["token_features"], true)           # targets (the batch) stay true


def test_share_follows_probability():
    lit = _lit(self_feed_prob=0.3)
    b = _batch(64)
    mixed = lit._self_feed(b["token_features"], b["theta"], 0.3)
    replaced = (mixed[:, 1:] != b["token_features"][:, 1:]).all(-1).float().mean().item()
    assert 0.2 < replaced < 0.4
    assert not mixed.requires_grad and lit.model.training   # no gradient; train mode restored


def test_validation_stays_teacher_forced_and_training_descends():
    lit = _lit(self_feed_prob=0.5)
    b = _batch()
    seen = _encode_inputs(lit)
    lit._flow_loss(b, "val")
    assert len(seen) == 1 and torch.equal(seen[0], b["token_features"])
    opt = torch.optim.Adam(lit.parameters(), lr=3e-3)
    first = None
    for _ in range(80):
        opt.zero_grad(); loss = lit._flow_loss(b, "train"); loss.backward(); opt.step()
        first = loss.item() if first is None else first
    assert loss.item() < first


def test_probability_is_checked():
    with pytest.raises(ValueError):
        GWFlowSurrogateLit(self_feed_prob=1.5, **KW)


def test_scale_stretches_the_fed_back_error():
    """self_feed_scale = 3: the context differs from the truth by 3x the model's own error."""
    b = _batch()
    one, three = _lit(self_feed_prob=1.0), _lit(self_feed_prob=1.0, self_feed_scale=3.0)
    three.load_state_dict(one.state_dict())
    torch.manual_seed(1); e1 = one._self_feed(b["token_features"], b["theta"], 1.0) - b["token_features"]
    torch.manual_seed(1); e3 = three._self_feed(b["token_features"], b["theta"], 1.0) - b["token_features"]
    assert one.hparams.self_feed_scale == 1.0                      # default: unchanged behaviour
    assert torch.allclose(e3, 3 * e1, atol=1e-5) and e1.abs().max() > 0
    assert torch.equal(e3[:, 0], torch.zeros_like(e3[:, 0]))       # first token still untouched

"""Paired Phase 2C replay masks only the chosen closed-loop gamma coordinates."""

from types import SimpleNamespace

import pytest
import torch

from holonomy_lm.lie_ops import qexp
from holonomy_lm.models import build_model
from holonomy_lm.triton_gauge_kernel import capture_v7_scan
from holonomy_lm.v7_block_intervention import mask_v7_feedback, parse_block_spec


def test_block_spec_and_validation_leave_no_partial_intervention():
    assert parse_block_spec("") == parse_block_spec("clean") == []
    assert parse_block_spec("3:20, 7:23") == [(3, 20), (7, 23)]
    for bad in ("3", "3:1,3:1", "0:1", "3:-1", "1:2,", "clean,3:1"):
        with pytest.raises(ValueError):
            parse_block_spec(bad)
    model = build_model("v7_closed_c", preset="nano", vocab_size=32)
    proj = model.layers[2].mixer.cl_gamma_proj
    h = torch.randn(1, 2, proj.in_features)
    clean = proj(h)
    for invalid in ((0, 0), (5, 0), (4, 0), (1, 0), (3, -1), (3, proj.out_features), (3, 0), (3, True)):
        with pytest.raises(ValueError):
            with mask_v7_feedback(model, [(3, 0), invalid]):
                pytest.fail("Invalid replay target was accepted")
        assert torch.equal(proj(h), clean)
    frame_free = build_model("v7_framefree_b", preset="nano", vocab_size=32)
    with pytest.raises(ValueError, match="closed-loop"):
        with mask_v7_feedback(frame_free, [(3, 1)]):
            pytest.fail("Frame-free B is not a closed-loop target")


def test_multilayer_mask_is_temporary_and_preserves_gradients():
    # Exercise the small preset's flattened block indices without allocating a full 57M model.
    layers = [SimpleNamespace(mixer=None) for _ in range(8)]
    a, b = torch.nn.Linear(3, 24), torch.nn.Linear(3, 24)
    for index, proj in ((2, a), (6, b)):
        layers[index].mixer = SimpleNamespace(closed_loop_mode="closed_loop_c", cl_gamma_proj=proj)
    model = SimpleNamespace(layers=layers)
    h = torch.randn(2, 5, 3, requires_grad=True)
    clean_a, clean_b = a(h), b(h)
    ref_a, ref_b = clean_a.clone(), clean_b.clone()
    ref_a[..., [0, 20]] = 0
    ref_b[..., 23] = 0
    params = (h, a.weight, a.bias, b.weight, b.bias)
    expected = torch.autograd.grad((ref_a + ref_b).sum(), params)
    with pytest.raises(RuntimeError, match="interrupted"):
        with mask_v7_feedback(model, parse_block_spec("3:20,7:23,3:0")):
            masked_a, masked_b = a(h), b(h)
            assert torch.equal(masked_a, ref_a) and torch.equal(masked_b, ref_b)
            actual = torch.autograd.grad((masked_a + masked_b).sum(), params)
            for got, ref in zip(actual, expected):
                assert torch.equal(got, ref)
            raise RuntimeError("interrupted")
    assert torch.equal(a(h), clean_a) and torch.equal(b(h), clean_b)


def test_replayed_model_uses_exact_scan_and_reports_effective_gamma():
    torch.manual_seed(42)
    model = build_model("v7_closed_c", preset="nano", vocab_size=32)
    proj = model.layers[2].mixer.cl_gamma_proj
    tokens = torch.randint(0, 32, (2, 8))
    before = {key: p.detach().clone() for key, p in model.named_parameters()}
    events, observed = {}, []
    with proj.register_forward_hook(lambda _m, _x, y: observed.append(y.detach())):
        with mask_v7_feedback(model, []):
            clean = model(tokens)["logits"]
        with mask_v7_feedback(model, [(3, 1)]), capture_v7_scan(events.__setitem__):
            loss = model(tokens, labels=tokens)["loss"]
        loss.backward()
        assert torch.equal(model(tokens)["logits"], clean)
    scan = events["forward"]
    assert torch.equal(observed[1], scan["gamma_fb"])
    assert not observed[1][..., 1].any() and observed[0][..., 1].ne(0).all()
    assert torch.equal(observed[1][..., 2:], observed[0][..., 2:])
    for key, v in (("qL", slice(0, 3)), ("qR", slice(3, 6))):
        torch.testing.assert_close(scan[key][:, :, 1], qexp(scan["gen"][:, :, 1, v]))
    assert events["backward"]["dgamma_fb"][..., 1].abs().sum() > 0
    assert not proj.weight.grad[1].any() and not proj.bias.grad[1].any()
    assert proj.weight.grad.abs().sum() > 0
    assert all(torch.equal(before[k], p) for k, p in model.named_parameters())

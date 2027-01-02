"""Read-only observation of the exact V7 reverse sweep."""

import pytest
import torch
import torch.nn.functional as F

from holonomy_lm.triton_gauge_kernel import capture_v7_scan, flash_closed_loop_spin4_scan


@pytest.mark.parametrize("use_init", [False, True])
def test_probe_preserves_outputs_and_all_gradients(use_init):
    rng = torch.Generator().manual_seed(751)
    shape = (2, 7, 3)
    gen = torch.randn(*shape, 6, generator=rng) * 0.25
    u, p = (F.normalize(torch.randn(*shape, 4, generator=rng), dim=-1) for _ in range(2))
    gamma = torch.randn(*shape, generator=rng) * 0.4
    inputs = [gen, u, p, gamma]
    if use_init:
        inputs.extend(torch.randn(2, 3, 4, generator=rng) for _ in range(2))
    args = tuple(x.requires_grad_() for x in inputs)
    weights = tuple(torch.randn(*shape, 4, generator=rng) for _ in range(4))

    events = {}
    with capture_v7_scan(events.__setitem__):
        observed = flash_closed_loop_spin4_scan(*args)
    assert list(events) == ["forward"]
    actual_grads = torch.autograd.grad(observed, args, weights)
    assert list(events) == ["forward", "backward"]
    bare = flash_closed_loop_spin4_scan(*args)
    expected_grads = torch.autograd.grad(bare, args, weights)
    for a, b in zip(observed + actual_grads, bare + expected_grads):
        assert torch.equal(a, b)

    forward, backward = events.values()
    assert set(forward) == {"gen", "u_hat", "p_hat", "gamma_fb", "qL", "qR", "CL", "CR"}
    assert set(backward) == {"adjoint", "dqL", "dqR", "dCL", "dCR", "dgen", "dgamma_fb"}
    for x in (*forward.values(), *backward.values()):
        assert x.shape[:3] == shape and x.dtype == torch.float32 and not x.requires_grad
    for key, x in zip(("gen", "u_hat", "p_hat", "gamma_fb"), args):
        assert torch.equal(forward[key], x)
    for key, x, dx in zip(("qL", "qR", "CL", "CR"), observed, weights):
        assert torch.equal(forward[key], x)
        assert torch.equal(backward["d" + key], dx)
    assert torch.equal(backward["dgen"], actual_grads[0])
    assert torch.equal(backward["dgamma_fb"], actual_grads[3])


@pytest.mark.parametrize("inject_nan", [False, True])
def test_identity_trace_is_reverse_sum_and_localizes_first_failure(inject_nan):
    # For identity rotations, the tangent carry is the reverse sum of dC.
    gen = torch.zeros(2, 5, 3, 6, requires_grad=True)
    unit = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(2, 5, 3, 4)
    events = {}
    with capture_v7_scan(events.__setitem__):
        _, _, cl, cr = flash_closed_loop_spin4_scan(gen, unit, unit, gen.new_zeros(2, 5, 3))
    dl, dr = torch.zeros_like(cl), torch.zeros_like(cr)
    dl[..., 1] = 1.0
    dr[1, 3, 2, 2] = float("nan") if inject_nan else -8.0
    torch.autograd.backward((cl, cr), (dl, dr))
    expected = torch.arange(5.0, 0.0, -1.0)[None, :, None].expand(2, 5, 3).clone()
    expected[1, :4, 2] = float("nan") if inject_nan else 8.0
    torch.testing.assert_close(events["backward"]["adjoint"], expected, equal_nan=True)


def test_context_restores_observer_after_exception_and_binds_to_forward():
    gen = torch.zeros(1, 2, 1, 6, requires_grad=True)
    unit = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(1, 2, 1, 4)
    args = (gen, unit, unit, gen.new_ones(1, 2, 1))
    calls = []
    with capture_v7_scan(lambda event, _: calls.append(event)):
        with pytest.raises(ValueError), capture_v7_scan(lambda *_: pytest.fail("leaked inner observer")):
            raise ValueError("abort inner scope")
        ql = flash_closed_loop_spin4_scan(*args)[0]
    flash_closed_loop_spin4_scan(*args)[0].sum().backward()
    assert calls == ["forward"]
    with capture_v7_scan(lambda *_: pytest.fail("backward should use the original observer")):
        ql.sum().backward()
    assert calls == ["forward", "backward"]

"""Regression tests for Spin(4) intervention gradients and Triton dispatch."""

from types import SimpleNamespace

import pytest
import torch

from holonomy_lm import triton_gauge_kernel as kernels


@pytest.mark.parametrize("mode", ["none", "zero_gamma", "identity_frame", "swap_frame"])
def test_zero_generator_intervention_gradients(mode):
    # For u = p = e0 and identity frames, z = 1. The derivative of the
    # imaginary part of each quaternion is (1 + gamma) I at zero.
    gen = torch.zeros(1, 2, 1, 6, requires_grad=True)
    unit = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(1, 2, 1, 4)
    gamma = torch.ones(1, 2, 1, requires_grad=True)
    out = kernels.closed_loop_spin4_intervene(
        gen, unit, unit, gamma, mode=mode, token_mask=torch.tensor([[True, False]]),
        donor_CL_prev=unit, donor_CR_prev=unit,
    )
    for q in out:
        torch.testing.assert_close(q, unit, atol=0, rtol=0)
    (out[0].sum() + out[1].sum()).backward()
    expected = torch.full_like(gen, 2.0)
    if mode == "zero_gamma":
        expected[:, 0] = 1.0
    torch.testing.assert_close(gen.grad, expected, atol=0, rtol=0)
    torch.testing.assert_close(gamma.grad, torch.zeros_like(gamma), atol=0, rtol=0)


def test_intervention_matches_analytical_adjoint_across_small_angles():
    # Include a nonzero generator cancelled by feedback, as well as angles
    # on both sides of the sinc series cutoff.
    gen = torch.zeros(1, 5, 1, 6)
    gen[0, :, 0, 0] = torch.tensor([0.25, 0.0, 1e-8, 0.04999, 0.05001])
    gen[..., 4] = -gen[..., 0]
    u = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(1, 5, 1, 4)
    gamma = torch.zeros(1, 5, 1)
    gamma[:, 0] = -1
    inputs = tuple(t.clone().requires_grad_() for t in (gen, u, u, gamma))
    ref = kernels.flash_closed_loop_spin4_scan(*inputs, force_pytorch=True)
    actual = kernels.closed_loop_spin4_intervene(*inputs, mode="none")[:4]
    for a, b in zip(actual, ref):
        torch.testing.assert_close(a, b)
    weights = torch.linspace(-1, 1, steps=ref[0].numel()).reshape_as(ref[0])
    grads = [torch.autograd.grad(outputs, inputs, (weights,) * 4) for outputs in (actual, ref)]
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("legacy,disable", [("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")])
def test_triton_disable_flags_apply_to_all_scans(monkeypatch, legacy, disable):
    monkeypatch.setattr(kernels, "_HAS_TRITON", True)
    monkeypatch.setenv("HOLONOMY_NO_TRITON", legacy)
    monkeypatch.setenv("HOLONOMY_DISABLE_TRITON", disable)
    cuda = SimpleNamespace(is_cuda=True, shape=(2, 5, 3, 6))
    enabled = legacy == disable == "0"
    assert kernels.is_triton_enabled(cuda, 16) == enabled
    assert kernels.is_triton_prefix_enabled(cuda) == enabled
    assert not kernels.is_triton_enabled(cuda, 7)
    assert not kernels.is_triton_prefix_enabled(SimpleNamespace(is_cuda=True, shape=(2, 1, 3, 6)))
    assert not kernels.is_triton_prefix_enabled(torch.empty(2, 5, 3, 6))
    monkeypatch.setattr(kernels, "_HAS_TRITON", False)
    assert not kernels.is_triton_enabled(cuda, 16)
    assert not kernels.is_triton_prefix_enabled(cuda)

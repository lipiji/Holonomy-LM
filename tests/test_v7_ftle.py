"""Independent checks of the V7 frame tangent map and trajectory diagnostics."""

import math

import pytest
import torch
import torch.nn.functional as F

from holonomy_lm.lie_ops import (
    params_to_skew,
    pool_so4_geometry,
    so4_gen_to_matrix,
    so4_geometric_compatibility_stats,
    spin4_to_matrix,
    v7_stretch_metrics,
)
from holonomy_lm.triton_gauge_kernel import closed_loop_spin4_intervene, flash_closed_loop_spin4_scan


def _random_inputs(B=2, T=7, N=3):
    rng = torch.Generator().manual_seed(37)

    def rand(*shape):
        return torch.randn(B, T, N, *shape, generator=rng)

    return rand(6) * 0.45, F.normalize(rand(4), dim=-1), F.normalize(rand(4), dim=-1), rand()


def test_stretch_matches_matrix_exp_autodiff():
    # Independent coordinates: perturb the initial matrix in the six elementary
    # planes and differentiate the final rotation as a 16-dimensional output.
    args = _random_inputs()
    gen, u, p, gamma = (v.double() for v in args)
    B, T, N = gamma.shape
    A = so4_gen_to_matrix(gen[..., :3], gen[..., 3:])
    trace = flash_closed_loop_spin4_scan(*args, force_pytorch=True)
    args[0].requires_grad_()
    metrics = v7_stretch_metrics(*args, *trace)
    assert all(not val.requires_grad and val.dtype == torch.float64 for val in metrics.values())
    assert metrics["J"].shape == (B, T, N)
    assert metrics["ftle"].shape == (B, N)
    torch.testing.assert_close(metrics["A_norm"], torch.linalg.matrix_norm(A, ord=2))
    assert metrics["gap"].min() >= -1e-10
    for i in range(B):
        for n in range(N):
            def evolve(x):
                c = torch.matrix_exp(params_to_skew(x, 4))
                for t in range(T):
                    z = u[i, t, n] @ c @ p[i, t, n]
                    c = torch.matrix_exp((1 + gamma[i, t, n] * z) * A[i, t, n]) @ c
                return c.flatten()

            jac = torch.autograd.functional.jacobian(evolve, gen.new_zeros(6))
            # Every elementary skew generator has Frobenius norm sqrt(2).
            expected = (torch.linalg.matrix_norm(jac, ord=2) / math.sqrt(2)).log() / T
            torch.testing.assert_close(metrics["ftle"][i, n], expected, atol=2e-6, rtol=2e-6)


def test_singular_and_orientation_reversing_steps():
    one, i = torch.eye(4, dtype=torch.double)[:2]
    gamma = one.new_tensor([-1, -2, -3, 0, 2]).view(1, 1, -1)
    p = one.expand(1, 1, gamma.numel(), 4)
    u = i.expand_as(p)
    # Pure rotation in (1,i), giving J = 1+gamma and five unit singular values.
    gen = torch.cat((u[..., 1:], -u[..., 1:]), dim=-1) * 0.5
    qL = one.new_tensor([math.cos(0.5), math.sin(0.5), 0, 0]).expand_as(p)
    qR = qL * one.new_tensor([1, -1, 1, 1])
    metrics = v7_stretch_metrics(gen, u, p, gamma, qL, qR, qL, qR)
    expected = (1 + gamma).abs().clamp_min(1)
    torch.testing.assert_close(metrics["J"], 1 + gamma)
    torch.testing.assert_close(metrics["kappa"], gamma.abs())
    torch.testing.assert_close(metrics["sigma_max"], expected)
    torch.testing.assert_close(metrics["ftle"], expected[:, 0].log())
    torch.testing.assert_close(metrics["gap"], torch.zeros_like(gamma[:, 0]))


def test_local_stretch_matches_dense_tangent_svd():
    gen, u, p, gamma = _random_inputs()
    qL, qR, CL, CR = flash_closed_loop_spin4_scan(gen, u, p, gamma, force_pytorch=True)
    metrics = v7_stretch_metrics(gen, u, p, gamma, qL, qR, CL, CR)
    gen, u, p, gamma = gen.double(), u.double(), p.double(), gamma.double()
    A = so4_gen_to_matrix(gen[..., :3], gen[..., 3:])
    C = spin4_to_matrix(F.normalize(CL.double(), dim=-1), F.normalize(CR.double(), dim=-1))
    C_prev = C.roll(1, dims=1)
    C_prev[:, 0] = torch.eye(4)
    w = (C_prev @ p.unsqueeze(-1)).squeeze(-1)
    R = torch.matrix_exp((1 + gamma * (u * w).sum(-1))[..., None, None] * A)
    basis = params_to_skew(torch.eye(6, dtype=torch.double), 4)
    slope = torch.einsum("...i,kij,...j->...k", u, basis, w)
    adj = R.unsqueeze(-3) @ basis @ R.mT.unsqueeze(-3)
    D = adj + (gamma.unsqueeze(-1) * slope)[..., None, None] * A.unsqueeze(-3)
    i, j = torch.triu_indices(4, 4, offset=1)
    tangent = D[..., i, j]
    torch.testing.assert_close(metrics["J"], torch.linalg.det(tangent))
    torch.testing.assert_close(metrics["sigma_max"], torch.linalg.svdvals(tangent)[..., 0])


def test_long_shears_cancel_or_reinforce_despite_identical_local_stretch():
    # At z=-1/2 and gamma=2 all rotations are identity, yet their derivatives
    # on the (J12,J13) subspace alternate S then S^-1 vs S then S^T, S=[1 1;0 1].
    T = 1024
    one, i, j = torch.eye(4, dtype=torch.double)[:3]
    q = one.expand(2, T, 1, 4)
    u = j.expand_as(q).clone()
    u[1, 1::2] = i
    p = (math.sqrt(3) * q - u) / 2
    axis = i.expand_as(q).clone()
    axis[0, 1::2] = -i
    axis[1, 1::2] = j
    gen = torch.cat((axis[..., 1:], -axis[..., 1:]), dim=-1) / (2 * math.sqrt(3))
    metrics = v7_stretch_metrics(gen, u, p, q.new_full(q.shape[:-1], 2), q, q, q, q)
    rate = math.log((1 + math.sqrt(5)) / 2)
    # A raw product would overflow a squared norm well before the last step.
    torch.testing.assert_close(metrics["J"], torch.ones_like(metrics["J"]))
    torch.testing.assert_close(metrics["log_sigma_max"], torch.full_like(metrics["J"], rate))
    torch.testing.assert_close(metrics["ftle"], q.new_tensor([[0], [rate]]), atol=1e-12, rtol=0)
    torch.testing.assert_close(metrics["gap"], q.new_tensor([[rate], [0]]), atol=1e-12, rtol=0)


@pytest.mark.parametrize("mode", ["zero_gamma", "identity_frame", "swap_frame"])
def test_read_port_and_geometry_pooling(mode):
    gen, u, p, gamma = _random_inputs()
    mask = torch.zeros(gamma.shape[:2], dtype=torch.bool)
    mask[:, ::2] = True
    opts = dict(mode=mode, token_mask=mask, donor_CL_prev=p.flip(0), donor_CR_prev=u.flip(0))
    qL, qR, CL, CR, prev_L, prev_R = closed_loop_spin4_intervene(gen, u, p, gamma, **opts)
    metrics = v7_stretch_metrics(gen, u, p, gamma, qL, qR, CL, CR, intervention=opts)
    assert (metrics["kappa"][mask] == 0).all()
    assert (metrics["sigma_max"][mask] == 1).all()
    assert (metrics["kappa"][~mask] > 0).all()
    expected = torch.zeros_like(gamma[mask]) if mode == "zero_gamma" else gamma[mask].abs()
    torch.testing.assert_close(metrics["gamma_abs"][mask], expected.double())
    rows = []
    for sl in (slice(None, 2), slice(2, None)):
        rows.append(so4_geometric_compatibility_stats(
            gen[:, sl, :, :3], gen[:, sl, :, 3:], u[:, sl], p[:, sl],
            prev_L[:, sl], prev_R[:, sl], gamma[:, sl],
            intervention={k: v[:, sl] if isinstance(v, torch.Tensor) else v for k, v in opts.items()},
        ))
    pooled = pool_so4_geometry(rows)
    for field in ("kappa", "sigma_max", "log_sigma_max"):
        assert pooled[field + "_mean"] == pytest.approx(metrics[field].mean().item(), abs=2e-6)
        assert pooled[field + "_max"] == pytest.approx(metrics[field].max().item(), abs=2e-6)


def test_nonfinite_trajectory_does_not_poison_other_svd_results():
    args = _random_inputs()
    trace = flash_closed_loop_spin4_scan(*args, force_pytorch=True)
    reference = v7_stretch_metrics(*args, *trace)
    trace[0][0, 2, 0, 0] = float("nan")
    metrics = v7_stretch_metrics(*args, *trace)
    for field in ("ftle", "gap"):
        bad = metrics[field].isnan()
        assert bad[0, 0] and bad.sum() == 1
        torch.testing.assert_close(metrics[field][~bad], reference[field][~bad])

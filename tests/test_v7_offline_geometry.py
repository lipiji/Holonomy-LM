"""Independent tangent and finite-time checks of the offline V7 geometry."""

import math

import pytest
import torch
import torch.nn.functional as F

from holonomy_lm.lie_ops import so4_gen_to_matrix, spin4_to_matrix, v7_stretch_metrics
from holonomy_lm.offline.geometry import adjacent_cosine, common_frame_terms, cross_terms, observed_maps
from holonomy_lm.triton_gauge_kernel import flash_closed_loop_spin4_scan


def _random_scan(t=13):
    rng = torch.Generator().manual_seed(181)

    def rand(*suffix):
        return torch.randn(2, t, 3, *suffix, generator=rng)

    args = rand(6) * 0.4, F.normalize(rand(4), dim=-1), F.normalize(rand(4), dim=-1), rand() * 0.7
    return *args, *flash_closed_loop_spin4_scan(*args, force_pytorch=True)


def test_each_step_matches_dense_so4_in_moving_coordinates():
    trace = _random_scan()
    trace[0].requires_grad_()
    x, y = common_frame_terms(*trace)
    assert all(v.dtype == torch.float64 and not v.requires_grad for v in (x, y))
    ref = v7_stretch_metrics(*trace)
    gen, u, p, gamma, ql, qr, cl, cr = (v.detach().double() for v in trace)
    eye = torch.eye(6, dtype=torch.double)
    M = x.unsqueeze(-1) * y.unsqueeze(-2)
    common = eye + M

    # Build left-trivialized tangent maps in physical 4x4 matrices, then
    # project onto the six Spin(4) basis vectors (squared Frobenius norm 4).
    basis = so4_gen_to_matrix(eye[:, :3], eye[:, 3:])
    C = spin4_to_matrix(F.normalize(cl, dim=-1), F.normalize(cr, dim=-1))
    prev = C.roll(1, dims=1)
    prev[:, 0] = torch.eye(4)
    w = (prev @ p.unsqueeze(-1)).squeeze(-1)
    b = torch.einsum("...i,kij,...j->...k", u, basis, w)
    R = spin4_to_matrix(F.normalize(ql, dim=-1), F.normalize(qr, dim=-1)).unsqueeze(-3)
    Q = torch.einsum("...iab,jab->...ji", R @ basis @ R.mT, basis) / 4
    D = observed_maps(*trace)
    assert D.shape == (*gamma.shape, 6, 6) and D.dtype == torch.float64 and not D.requires_grad
    expected = Q + (gamma[..., None] * gen).unsqueeze(-1) * b.unsqueeze(-2)
    torch.testing.assert_close(D, expected, rtol=1e-12, atol=1e-12)
    P, dense, transformed = eye, eye, eye
    for t in range(gen.shape[1]):
        old, P = P, Q[:, t] @ P
        torch.testing.assert_close(common[:, t], P.mT @ D[:, t] @ old, rtol=1e-12, atol=1e-12)
        dense = D[:, t] @ dense
        transformed = common[:, t] @ transformed
        torch.testing.assert_close(torch.linalg.svdvals(dense), torch.linalg.svdvals(transformed),
                                   rtol=1e-11, atol=1e-11)
    ftle = torch.linalg.svdvals(transformed)[..., 0].log() / gen.shape[1]
    torch.testing.assert_close(ftle, ref["ftle"], rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(torch.linalg.matrix_norm(M), ref["kappa"])
    torch.testing.assert_close(torch.linalg.det(common), ref["J"], atol=1e-6, rtol=1e-6)

    score, valid, raw = cross_terms(x, y)
    exact = (M[:, 1:] @ M[:, :-1]).diagonal(dim1=-2, dim2=-1).sum(-1)
    scale = torch.linalg.matrix_norm(M)
    assert valid.all()
    torch.testing.assert_close(raw, exact)
    torch.testing.assert_close(score, exact / (scale[:, 1:] * scale[:, :-1]))


def test_transport_shuffle_and_common_frame_shuffle_preserve_local_values_but_differ():
    scan = _random_scan(4)
    D = observed_maps(*scan)
    x, y = common_frame_terms(*scan)
    common = torch.eye(6, dtype=torch.double) + x.unsqueeze(-1) * y.unsqueeze(-2)
    torch.testing.assert_close(torch.linalg.svdvals(D), torch.linalg.svdvals(common),
                               rtol=1e-12, atol=1e-12)

    def shuffled_spectrum(maps):
        return torch.linalg.svdvals(maps[:, 3] @ maps[:, 1] @ maps[:, 2] @ maps[:, 0])

    assert (shuffled_spectrum(D) - shuffled_spectrum(common)).abs().max() > 0.01


def test_sign_sensitive_reciprocal_shears_despite_matching_cosines():
    # The tangent products alternate S,S^T or S,S^{-T} on a two-plane.
    # All local rotation angles vanish and both share the same local stretch.
    one, i, j = torch.eye(4, dtype=torch.double)[:3]
    q = one.expand(2, 1024, 1, 4)
    u = j.expand_as(q).clone()
    u[:, 1::2] = i
    p = (math.sqrt(3) * q - u) / 2
    axis = i.expand_as(q).clone()
    axis[0, 1::2] = j
    axis[1, 1::2] = -j
    h = 0.05
    gen = torch.cat((axis[..., 1:], -axis[..., 1:]), dim=-1) * (h / (2 * math.sqrt(3)))
    gamma = q.new_full(q.shape[:-1], 2)
    for value, expected in ((u, 0.0), (p, 0.75), (gen, 0.0)):
        cosine, valid = adjacent_cosine(value)
        assert valid.all()
        torch.testing.assert_close(cosine, torch.full_like(cosine, expected))
    x, y = common_frame_terms(gen, u, p, gamma, q, q, q, q)
    score, valid, raw = cross_terms(x, y)
    assert valid.all()
    signs = q.new_tensor([1, -1])[:, None, None].expand_as(score)
    torch.testing.assert_close(score, signs)
    torch.testing.assert_close(raw, signs * h**2)
    metrics = v7_stretch_metrics(gen, u, p, gamma, q, q, q, q)
    torch.testing.assert_close(metrics["ftle"][0, 0], q.new_tensor(math.asinh(h / 2)))
    assert 0 <= metrics["ftle"][1, 0] < 2e-5


def test_zero_feedback_and_undefined_directions_are_masked():
    v = torch.zeros(1, 6, 1, 6)
    v[..., 0] = torch.tensor([1., 0., 1., -1., 1e-20, 1.])[:, None]
    score, valid, raw = cross_terms(v, torch.ones_like(v))
    cosine, cos_valid = adjacent_cosine(v)
    assert valid.flatten().tolist() == [False, False, True, True, True]
    assert torch.equal(cos_valid, valid)
    assert cosine.flatten().tolist() == [0, 0, -1, -1, 1]
    torch.testing.assert_close(score, cosine / 6)
    assert not raw[~valid].any()
    assert not cross_terms(torch.ones_like(v), torch.zeros_like(v))[1].any()
    v[:, 5] = float("nan")
    assert not adjacent_cosine(v)[1][:, -1].any()
    assert not cross_terms(v, v)[1][:, -1].any()


def test_one_token_has_no_adjacent_pairs_and_invalid_shapes_are_rejected():
    trace = _random_scan(1)
    x, y = common_frame_terms(*trace)
    assert x.shape == y.shape == (2, 1, 3, 6)
    assert all(t.shape == (2, 0, 3) for t in (*adjacent_cosine(x), *cross_terms(x, y)))
    with pytest.raises(ValueError):
        common_frame_terms(trace[0], trace[1][..., :3], *trace[2:])
    with pytest.raises(ValueError):
        common_frame_terms(*(t[:, :0] for t in trace))
    with pytest.raises(ValueError):
        cross_terms(x, y[:, :, :1])
    with pytest.raises(ValueError):
        adjacent_cosine(x.squeeze(1))

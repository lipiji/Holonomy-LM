"""Read-only diagnostics of identity-initialized V7-C trajectories in a common frame."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..lie_ops import _local_stretch, dyadic_gauge_scan, spin4_act, spin4_to_matrix


def _observed_terms(gen, u_hat, p_hat, gamma_fb, qL, qR, CL, CR):
    if gen.ndim != 4 or not gen.shape[1] or gen.shape[-1] != 6:
        raise ValueError("gen must have shape (B,T,N,6) with T > 0")
    shape = gen.shape[:-1]
    if gamma_fb.shape != shape or any(t.shape != (*shape, 4) for t in (u_hat, p_hat, qL, qR, CL, CR)):
        raise ValueError("expected gamma_fb (B,T,N) and probes/rotations (B,T,N,4)")

    # Use the measured trajectory for the feedback read, as in v7_stretch_metrics.
    gen, gamma = gen.double(), gamma_fb.double()
    identity = gen.new_zeros(shape[0], 1, shape[2], 4)
    identity[..., 0] = 1
    prev_l = torch.cat((identity, F.normalize(CL[:, :-1].double(), dim=-1)), dim=1)
    prev_r = torch.cat((identity, F.normalize(CR[:, :-1].double(), dim=-1)), dim=1)
    w = spin4_act(prev_l, prev_r, p_hat.double())
    b, _, _, _ = _local_stretch(gen, u_hat.double(), w, gamma)

    # Spin(4) acts on tangent coordinates by two independent 3x3 rotations.
    q = F.normalize(torch.stack((qL, qR), dim=-2).double(), dim=-1)
    return gen, gamma, b, spin4_to_matrix(q, q)[..., 1:, 1:].contiguous()


@torch.no_grad()
def observed_maps(
    gen: torch.Tensor, u_hat: torch.Tensor, p_hat: torch.Tensor, gamma_fb: torch.Tensor,
    qL: torch.Tensor, qR: torch.Tensor, CL: torch.Tensor, CR: torch.Tensor,
) -> torch.Tensor:
    """FP64 D_t = Ad(R_t) + gamma_t gen_t b_t^T in scan coordinates, shape (B,T,N,6,6).

    A permutation of these maps moves the orthogonal transport together with
    each rank-one update. The original product agrees in singular values with
    the common-frame product, while permuted products can differ.
    """
    gen, gamma, b, adj = _observed_terms(gen, u_hat, p_hat, gamma_fb, qL, qR, CL, CR)
    maps = (gamma.unsqueeze(-1) * gen).unsqueeze(-1) * b.unsqueeze(-2)
    maps[..., :3, :3] += adj[..., 0, :, :]
    maps[..., 3:, 3:] += adj[..., 1, :, :]
    return maps


@torch.no_grad()
def common_frame_terms(
    gen: torch.Tensor, u_hat: torch.Tensor, p_hat: torch.Tensor, gamma_fb: torch.Tensor,
    qL: torch.Tensor, qR: torch.Tensor, CL: torch.Tensor, CR: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP64 factors x,y of shape (B,T,N,6) for the entire observed scan.

    With D_t = Q_t + gamma_t gen_t b_t^T, Q_t = Ad(R_t), P_t = Q_t ... Q_1,
    P_0 = I, the transformed derivative is

        P_t^T D_t P_{t-1} = I + x_t y_t^T
        x_t = gamma_t P_t^T gen_t,   y_t = P_{t-1}^T b_t.

    All contiguous products retain their singular values by telescoping.
    Form these pairs before shuffling. A permutation must keep both factors
    of each token together and must not recompute the prefix rotations.
    """
    gen, gamma, b, adj = _observed_terms(gen, u_hat, p_hat, gamma_fb, qL, qR, CL, CR)
    # Recompose the observed Q in FP64 to avoid accumulated FP32 frame error.
    prefix = dyadic_gauge_scan(adj)

    def pullback(frame, v):
        return (frame.mT @ v.unflatten(-1, (2, 3)).unsqueeze(-1)).flatten(-3)

    # Q_t fixes gen_t in exact arithmetic. Using the inclusive frame on
    # the output also accounts for rounding in the recorded step quaternion.
    x = gamma.unsqueeze(-1) * pullback(prefix, gen)
    y = torch.cat((b[:, :1], pullback(prefix[:, :-1], b[:, 1:])), dim=1)
    return x, y


def _unit(v):
    norm = torch.linalg.vector_norm(v, dim=-1)
    valid = (norm > 0) & torch.isfinite(norm)
    return v / norm.masked_fill(~valid, 1).unsqueeze(-1), valid


@torch.no_grad()
def adjacent_cosine(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Consecutive direction cosines and valid-pair mask, each (B,T-1,N)."""
    if v.ndim != 4 or not v.shape[1]:
        raise ValueError("expected a (B,T,N,d) vector sequence with T > 0")
    unit, valid = _unit(v.double())
    valid = valid[:, 1:] & valid[:, :-1]
    cosine = (unit[:, 1:] * unit[:, :-1]).sum(-1).clamp(-1, 1)
    return cosine.masked_fill(~valid, 0), valid


@torch.no_grad()
def cross_terms(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalized trace, valid-pair mask and raw tr(M_{t+1} M_t), each (B,T-1,N).

    M_t = x_t y_t^T. The two cross contractions include the signs of gamma.
    A zero term makes the normalized statistic undefined. Exclude masked pairs
    from its mean even though they contribute zero to the raw trace.
    """
    if x.shape != y.shape or x.ndim != 4 or not x.shape[1] or x.shape[-1] != 6:
        raise ValueError("expected matching (B,T,N,6) factors with T > 0")

    def trace(a, b):
        return (a[:, :-1] * b[:, 1:]).sum(-1) * (a[:, 1:] * b[:, :-1]).sum(-1)

    x, y = x.double(), y.double()
    ux, vx = _unit(x)
    uy, vy = _unit(y)
    valid = vx & vy
    valid = valid[:, :-1] & valid[:, 1:]
    score = trace(ux, uy).clamp(-1, 1).masked_fill(~valid, 0)
    return score, valid, trace(x, y)

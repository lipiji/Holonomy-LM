"""Exact Lie-group SO(k), Spin(4) dual-quaternion, Wilson-loop, and Riemannian primitives."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. General Non-Abelian SO(k) Primitives (Surjective Lie Exp / Exact BCH Log)
# ---------------------------------------------------------------------------

def skew_symmetric(A: torch.Tensor) -> torch.Tensor:
    """Project arbitrary (..., k, k) tensor onto Lie algebra so(k)."""
    return 0.5 * (A - A.transpose(-1, -2))


def params_to_skew(vec: torch.Tensor, k: int) -> torch.Tensor:
    """Map compact (..., k*(k-1)//2) upper-triangular params to skew-symmetric so(k)."""
    orig_shape = vec.shape[:-1]
    mat = vec.new_zeros(*orig_shape, k, k)
    idx = torch.triu_indices(k, k, offset=1, device=vec.device)
    mat[..., idx[0], idx[1]] = vec
    mat[..., idx[1], idx[0]] = -vec
    return mat


def exp_so(omega: torch.Tensor) -> torch.Tensor:
    """Surjective exponential map exp: so(k) -> SO(k)."""
    return torch.matrix_exp(skew_symmetric(omega))


def log_so(U: torch.Tensor) -> torch.Tensor:
    """Exact principal Lie logarithm log: SO(k) -> so(k) for BCH concept folding."""
    import numpy as np
    from scipy.linalg import logm

    orig_device = U.device
    orig_dtype = U.dtype
    arr = U.detach().cpu().numpy().astype(np.float64)
    lead_shape = arr.shape[:-2]
    k = arr.shape[-1]
    flat = arr.reshape(-1, k, k)
    out = np.empty_like(flat)
    for idx in range(flat.shape[0]):
        L = np.real(logm(flat[idx]))
        out[idx] = 0.5 * (L - L.T)
    return torch.from_numpy(out.reshape(*lead_shape, k, k)).to(device=orig_device, dtype=orig_dtype)


def riemannian_step_sphere(psi: torch.Tensor, grad_ascent: torch.Tensor, lr: float) -> torch.Tensor:
    """Exact Riemannian tangent projection + unit-sphere retraction on S^{k-1}."""
    radial = (grad_ascent * psi).sum(dim=-1, keepdim=True)
    tangent = grad_ascent - radial * psi
    return F.normalize(psi + lr * tangent, dim=-1, eps=1e-8)


def riemannian_step_so(U: torch.Tensor, staple: torch.Tensor, lr: float) -> torch.Tensor:
    """Exact right-invariant Riemannian ascent step on SO(k) toward local Staple."""
    omega = skew_symmetric(staple @ U.transpose(-1, -2))
    return exp_so(lr * omega) @ U


def wilson_loop_curvature(W_loop: torch.Tensor) -> torch.Tensor:
    """Normalized Wilson loop curvature kappa in [0, 2] for SO(k)^m holonomy W_loop."""
    k = W_loop.shape[-1]
    m = W_loop.shape[-3]
    tr = W_loop.diagonal(dim1=-2, dim2=-1).sum(dim=(-1, -2))
    return 1.0 - tr / (m * k)


def procrustes_so(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Exact closed-form gauge transformation g in SO(k)^m minimizing ||dst - g @ src||^2."""
    C = torch.einsum("nmk,nml->mkl", dst, src)
    U_svd, _, Vh = torch.linalg.svd(C)
    det = torch.linalg.det(U_svd @ Vh)
    S = torch.ones(C.shape[0], C.shape[-1], device=C.device, dtype=C.dtype)
    S[:, -1] = torch.where(det < 0, -1.0, 1.0)
    return torch.einsum("mij,mj,mjl->mil", U_svd, S, Vh)


# ---------------------------------------------------------------------------
# 2. Closed-Form Spin(4) = SU(2)_L x SU(2)_R Dual-Quaternion Primitives
# ---------------------------------------------------------------------------

def qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of quaternions (..., 4) in (w, x, y, z) convention."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def qconj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate (exact inverse for unit quaternions, 0 FLOPs)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)


def qexp(v: torch.Tensor) -> torch.Tensor:
    """Exact surjective exponential map su(2) (..., 3) -> SU(2) (..., 4)."""
    theta = torch.linalg.norm(v, dim=-1, keepdim=True)
    sinc = torch.where(theta > 1e-6, torch.sin(theta) / theta.clamp_min(1e-6), 1.0 - theta * theta / 6.0)
    return torch.cat([torch.cos(theta), sinc * v], dim=-1)


def qlog(q: torch.Tensor) -> torch.Tensor:
    """Exact principal logarithm SU(2) (..., 4) -> su(2) (..., 3)."""
    q = F.normalize(q, dim=-1, eps=1e-8)
    w = q[..., :1].clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    u = q[..., 1:]
    u_norm = torch.linalg.norm(u, dim=-1, keepdim=True)
    theta = torch.acos(w)
    scale = torch.where(u_norm > 1e-6, theta / u_norm.clamp_min(1e-6), torch.ones_like(u_norm))
    return scale * u


def spin4_act(qL: torch.Tensor, qR: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Exact SO(4) action via Spin(4) double cover: x -> qL * x * conj(qR)."""
    return qmul(qmul(qL, x), qconj(qR))


def spin4_compose(
    qL2: torch.Tensor, qR2: torch.Tensor, qL1: torch.Tensor, qR1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact composition U2 o U1 in Spin(4) -> (qL2*qL1, qR2*qR1)."""
    return qmul(qL2, qL1), qmul(qR2, qR1)


def spin4_trace(qL: torch.Tensor, qR: torch.Tensor) -> torch.Tensor:
    """Exact SO(4) trace identity: Tr_{SO(4)}(qL, qR) = 4 * Re(qL) * Re(qR)."""
    return 4.0 * qL[..., 0] * qR[..., 0]


def spin4_to_matrix(qL: torch.Tensor, qR: torch.Tensor) -> torch.Tensor:
    """Convert unit dual quaternions (qL, qR) of shape (..., 4) to exact 4x4 SO(4) matrices.

    Computes M = L(qL) @ R(conj(qR)) with zero matrix_exp overhead (BF16/Tensor-Core friendly).
    """
    a, b, c, d = qL.unbind(-1)
    p, q, r, s = qR.unbind(-1)

    L = torch.stack(
        [
            torch.stack([a, -b, -c, -d], dim=-1),
            torch.stack([b,  a, -d,  c], dim=-1),
            torch.stack([c,  d,  a, -b], dim=-1),
            torch.stack([d, -c,  b,  a], dim=-1),
        ],
        dim=-2,
    )
    R_bar = torch.stack(
        [
            torch.stack([ p,  q,  r,  s], dim=-1),
            torch.stack([-q,  p, -s,  r], dim=-1),
            torch.stack([-r,  s,  p, -q], dim=-1),
            torch.stack([-s, -r,  q,  p], dim=-1),
        ],
        dim=-2,
    )
    return L @ R_bar


def quaternion_chunk_product(q: torch.Tensor) -> torch.Tensor:
    """Parallel O(log C) quaternion product along dim=1: returns q[:, C-1] * ... * q[:, 0].

    Args:
        q: (N, C, m, 4) unit quaternions.
    Returns:
        prod: (N, m, 4) exact cumulative chunk product.
    """
    cur = q
    while cur.shape[1] > 1:
        L = cur.shape[1]
        half = L // 2
        left = cur[:, 0 : 2 * half : 2]
        right = cur[:, 1 : 2 * half : 2]
        merged = qmul(right, left)  # apply earlier (left) then later (right)
        if L % 2 == 1:
            cur = torch.cat([merged, cur[:, -1:]], dim=1)
        else:
            cur = merged
    return F.normalize(cur[:, 0], dim=-1, eps=1e-8)


def quaternion_prefix_product(
    q: torch.Tensor,
    q_init: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strictly causal parallel O(log T) Hillis-Steele inclusive quaternion prefix product.

    Computes Q[:, t] = q[:, t] * q[:, t-1] * ... * q[:, 0] * q_init for every t in 0..T-1
    with per-step unit normalization so ||Q[:, t]|| == 1 over arbitrary context lengths.

    Args:
        q     : (B, T, N, 4) per-token unit quaternions.
        q_init: optional (B, N, 4) incoming cumulative unit quaternion from prior streaming chunk.
    Returns:
        Q     : (B, T, N, 4) cumulative unit quaternions (FP32).
    """
    cur = F.normalize(q.float(), dim=-1, eps=1e-8)
    T = cur.shape[1]
    offset = 1
    while offset < T:
        composed = F.normalize(qmul(cur[:, offset:], cur[:, :-offset]), dim=-1, eps=1e-8)
        cur = torch.cat([cur[:, :offset], composed], dim=1)
        offset <<= 1
    if q_init is not None:
        cur = F.normalize(qmul(cur, q_init.float().unsqueeze(1)), dim=-1, eps=1e-8)
    return cur


def dyadic_gauge_scan(U_steps: torch.Tensor) -> torch.Tensor:
    """Parallel prefix composition in SO(k)^m using Hillis-Steele scan (O(log T) depth)."""
    cur = U_steps
    offset = 1
    while offset < cur.shape[1]:
        composed = cur[:, offset:] @ cur[:, :-offset]
        cur = torch.cat([cur[:, :offset], composed], dim=1)
        offset <<= 1
    return cur


# ---------------------------------------------------------------------------
# 3. V7-Continuous Exact so(4) Generator & Geometric Compatibility Primitives
# ---------------------------------------------------------------------------

def so4_gen_to_matrix(vL: torch.Tensor, vR: torch.Tensor) -> torch.Tensor:
    """Map dual su(2) generators (vL, vR) of shape (..., 3) to exact 4x4 skew-symmetric A in so(4).

    Satisfies the exact Lie exponential identity:
        torch.matrix_exp(s * so4_gen_to_matrix(vL, vR)) == spin4_to_matrix(qexp(s * vL), qexp(s * vR))
    for every scalar s in R.
    """
    a, b, c = vL.unbind(-1)
    p, q, r = vR.unbind(-1)
    z = torch.zeros_like(a)
    d1, d2, d3 = a - p, b - q, c - r
    s1, s2, s3 = a + p, b + q, c + r
    return torch.stack(
        [
            torch.stack([z,  -d1, -d2, -d3], dim=-1),
            torch.stack([d1,   z, -s3,  s2], dim=-1),
            torch.stack([d2,  s3,   z, -s1], dim=-1),
            torch.stack([d3, -s2,  s1,   z], dim=-1),
        ],
        dim=-2,
    )


def so4_gen_act(vL: torch.Tensor, vR: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Matrix-free action A(vL, vR) @ x = (0, vL) * x - x * (0, vR) in R^4."""
    z = torch.zeros_like(vL[..., :1])
    qL_pure = torch.cat([z, vL], dim=-1)
    qR_pure = torch.cat([z, vR], dim=-1)
    return qmul(qL_pure, x) - qmul(x, qR_pure)


def so4_project_compatible(vL: torch.Tensor, vR: torch.Tensor, u_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact projection A_perp = P A P onto the stabilizer so(3)_{u_hat} (A_perp^T u_hat == 0).

    Useful for theoretical verification of the unified distance identity:
        ||A - P A P||_F^2 == 2 ||A^T u_hat||_2^2.
    """
    A = so4_gen_to_matrix(vL, vR)
    eye = torch.eye(4, device=A.device, dtype=A.dtype)
    P = eye - u_hat.unsqueeze(-1) * u_hat.unsqueeze(-2)
    A_perp = P @ A @ P
    # Recover exact (vL_perp, vR_perp) from skew-symmetric entries:
    # A[1,0]=vL1-vR1, A[2,0]=vL2-vR2, A[3,0]=vL3-vR3
    # A[3,2]=vL1+vR1, A[1,3]=vL2+vR2, A[2,1]=vL3+vR3
    d1, d2, d3 = A_perp[..., 1, 0], A_perp[..., 2, 0], A_perp[..., 3, 0]
    s1, s2, s3 = A_perp[..., 3, 2], A_perp[..., 1, 3], A_perp[..., 2, 1]
    vL_p = 0.5 * torch.stack([s1 + d1, s2 + d2, s3 + d3], dim=-1)
    vR_p = 0.5 * torch.stack([s1 - d1, s2 - d2, s3 - d3], dim=-1)
    return vL_p, vR_p


def _feedback_read(
    w: torch.Tensor,
    p: torch.Tensor,
    gamma: torch.Tensor,
    intervention: dict | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the read vector, applied gamma and recipient derivative coefficient."""
    if not intervention:
        return w, gamma, gamma
    mode = intervention.get("mode", "none")
    mask = intervention.get("token_mask")
    hit = torch.ones_like(gamma, dtype=torch.bool) if mask is None else mask.unsqueeze(-1)
    if mode == "zero_gamma":
        gamma = gamma.masked_fill(hit, 0)
    elif mode in ("identity_frame", "swap_frame"):
        # An external read still changes the angle, but its derivative w.r.t.
        # the recipient's frame vanishes. Keep the actual step rotation.
        external = p if mode == "identity_frame" else spin4_act(
            intervention["donor_CL_prev"].to(p), intervention["donor_CR_prev"].to(p), p
        )
        return torch.where(hit.unsqueeze(-1), external, w), gamma, gamma.masked_fill(hit, 0)
    return w, gamma, gamma


def _local_stretch(
    gen: torch.Tensor, u: torch.Tensor, w: torch.Tensor, local_gamma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rank-one tangent data for every token. Works for singular and reversed maps too."""
    # b.x = u^T X w, where x=(xL,xR) encodes X in spin(4). These coordinates
    # rescale the whole tangent metric by one common constant. For unit probes
    # ||b|| = sqrt(2(1-z²)); computing it directly is stable even near |z|=1.
    wc = qconj(w)
    b = torch.cat((qmul(u, wc)[..., 1:], -qmul(wc, u)[..., 1:]), dim=-1)
    kappa = local_gamma.abs() * gen.norm(dim=-1) * b.norm(dim=-1)
    J = 1 + local_gamma * (gen * b).sum(-1)
    sigma = (0.5 * ((4 * J + kappa.square()).clamp_min(0).sqrt() + kappa)).clamp_min(1)
    return b, kappa, J, sigma


@torch.no_grad()
def v7_stretch_metrics(
    gen: torch.Tensor, u_hat: torch.Tensor, p_hat: torch.Tensor, gamma_fb: torch.Tensor,
    qL: torch.Tensor, qR: torch.Tensor, CL: torch.Tensor, CR: torch.Tensor,
    *, intervention: dict | None = None,
) -> dict[str, torch.Tensor]:
    """Read-only frame diagnostics along an actual identity-initialized V7 scan.

    Inputs and inclusive scan outputs have shape (B,T,N,d), except gamma_fb
    (B,T,N). Returns FP64 per-step (B,T,N) metrics and per-trajectory (B,N)
    ftle = log ||D_T ... D_1||_2 / T and gap = mean(log sigma_max) - ftle.
    This differentiates only the frame dynamics at fixed token inputs. Supply
    the matching intervention if qL/qR/CL/CR came from an intervened scan.
    """
    if gen.ndim != 4 or not gen.shape[1] or gen.shape[-1] != 6:
        raise ValueError("gen must have shape (B,T,N,6) with T > 0")
    B, T, N, _ = gen.shape
    if gamma_fb.shape != (B, T, N) or any(
        t.shape != (B, T, N, 4) for t in (u_hat, p_hat, qL, qR, CL, CR)
    ):
        raise ValueError("expected gamma_fb (B,T,N) and probes/rotations (B,T,N,4)")

    gen, u, p = gen.double(), u_hat.double(), p_hat.double()
    identity = gen.new_zeros(B, 1, N, 4)
    identity[..., 0] = 1
    prev_L = torch.cat((identity, F.normalize(CL[:, :-1].double(), dim=-1)), dim=1)
    prev_R = torch.cat((identity, F.normalize(CR[:, :-1].double(), dim=-1)), dim=1)
    w, gamma, local_gamma = _feedback_read(
        spin4_act(prev_L, prev_R, p), p, gamma_fb.double(), intervention,
    )
    b, kappa, J, sigma = _local_stretch(gen, u, w, local_gamma)
    log_sigma = sigma.log()

    # X = dC C^T evolves by D = Ad_R + gamma gen b^T. Ad_R fixes gen,
    # hence drops out of the local singular values, but NOT the product.
    # Time-major storage gives a contiguous batch of 6x6 matrices per step.
    a = (local_gamma.unsqueeze(-1) * gen).transpose(0, 1).contiguous()
    steps = a.unsqueeze(-1) * b.transpose(0, 1).unsqueeze(-2)
    for start, q in ((0, qL), (3, qR)):
        q = F.normalize(q.double(), dim=-1)
        adj = spin4_to_matrix(q, q)[..., 1:, 1:]
        steps[..., start:start+3, start:start+3] += adj.transpose(0, 1)

    # One scale for all six columns preserves their relative sizes and
    # correlations. A single-vector power iteration can miss the top direction.
    eye = torch.eye(6, device=gen.device, dtype=gen.dtype)
    product = eye.expand(B * N, 6, 6)
    log_scale = gen.new_zeros(B * N)
    for step in steps.flatten(1, 2).unbind(0):
        product = torch.bmm(step, product)
        scale = torch.linalg.vector_norm(product, dim=(-1, -2))
        log_scale += scale.log()
        product = product / scale.clamp_min(torch.finfo(gen.dtype).tiny)[..., None, None]
    # Never feed NaNs to the SVD solver. Keep the offending trajectory visible
    # to the caller's non-finite guard without losing the rest of the batch.
    valid = torch.isfinite(product).all(dim=(-1, -2))
    safe = torch.where(valid[..., None, None], product, eye)
    ftle = (log_scale + torch.linalg.svdvals(safe)[..., 0].log()) / T
    ftle = ftle.masked_fill(~valid, float("nan")).view(B, N)
    return {
        "gamma_abs": gamma.abs(),
        "A_norm": gen[..., :3].norm(dim=-1) + gen[..., 3:].norm(dim=-1),
        "kappa": kappa, "J": J, "sigma_max": sigma, "log_sigma_max": log_sigma,
        "ftle": ftle, "gap": log_sigma.mean(dim=1) - ftle,
    }


@torch.no_grad()
def so4_geometric_compatibility_stats(
    vL: torch.Tensor,
    vR: torch.Tensor,
    u_hat: torch.Tensor,
    p_hat: torch.Tensor,
    CL_prev: torch.Tensor,
    CR_prev: torch.Tensor,
    gamma_fb: torch.Tensor,
    *,
    intervention: dict | None = None,
) -> dict[str, float]:
    """Compute exact V7-Continuous geometric compatibility, diffeomorphism & Jacobian diagnostics.

    Measures:
      - compat_ratio      : E[ ||A^T u_hat||_2 / ||A||_2 ] (0 = perfect QND-like compatibility A^T u = 0)
      - compat_ratio_rand : matched baseline using random unit probes on the SAME learned generators A
      - compat_alignment  : compat_ratio_rand - compat_ratio (>0 => emergent geometric alignment!)
      - diffeo_exact_frac : frac( |gamma| * ||A^T u_hat||_2 < 1 )  (true necessary & sufficient condition)
      - diffeo_cons_frac  : frac( |gamma| * ||A||_2 < 1 )          (conservative sufficient condition)
      - goldilocks_frac   : frac( |gamma| * ||A||_2 >= 1  AND  |gamma| * ||A^T u_hat||_2 < 1 )
      - jacobian_mean/std : tangent volume multiplier J = 1 + gamma * u_hat^T A C_{t-1} p_hat
      - kappa, sigma_max, log_sigma_max : local rank-one norm and stretch diagnostics
    """
    vLf, vRf = vL.float(), vR.float()
    uf, pf = u_hat.float(), p_hat.float()
    gfb = gamma_fb.float()

    # Exact spectral 2-norm of A in so(4) is ||vL||_2 + ||vR||_2
    A_op = (vLf.norm(dim=-1) + vRf.norm(dim=-1)).clamp_min(1e-8)
    # A^T u = -A u => ||A^T u||_2 = ||A u||_2
    Au = so4_gen_act(vLf, vRf, uf)
    ATu_norm = Au.norm(dim=-1)

    # Repeatable, paired random directions. Diagnostics must not advance the
    # caller's training or sampling RNG on CPU or CUDA.
    rng = torch.Generator(device=uf.device).manual_seed(0)
    probe = torch.randn(uf.shape, dtype=uf.dtype, device=uf.device, generator=rng)
    u_rand = F.normalize(probe, dim=-1, eps=1e-8)
    ATu_rand_norm = so4_gen_act(vLf, vRf, u_rand).norm(dim=-1)

    active = A_op > 1e-5
    n_active = active.sum()
    c_ratio = ((ATu_norm / A_op) * active).sum() / n_active.clamp_min(1)
    c_rand = ((ATu_rand_norm / A_op) * active).sum() / n_active.clamp_min(1)

    w, gfb, local_gamma = _feedback_read(
        spin4_act(CL_prev.float(), CR_prev.float(), pf), pf, gfb, intervention,
    )
    z = (uf * w).sum(dim=-1)
    _, kappa, J, sigma = _local_stretch(torch.cat((vLf, vRf), dim=-1), uf, w, local_gamma)
    log_sigma = sigma.log()

    exact_lhs = local_gamma.abs() * ATu_norm
    cons_lhs = local_gamma.abs() * A_op
    exact_ok = exact_lhs < 1.0
    cons_ok = cons_lhs < 1.0
    goldilocks = (~cons_ok) & exact_ok

    # One device transfer for all scalars. Keep full precision for pooling.
    stats = {
        "active_count": n_active.float(),
        "compat_ratio": c_ratio,
        "compat_ratio_rand": c_rand,
        "compat_alignment": c_rand - c_ratio,
        "diffeo_exact_lhs_mean": exact_lhs.mean(),
        "diffeo_cons_lhs_mean": cons_lhs.mean(),
        "diffeo_exact_frac": exact_ok.float().mean(),
        "diffeo_cons_frac": cons_ok.float().mean(),
        "goldilocks_frac": goldilocks.float().mean(),
        "jacobian_mean": J.mean(),
        "jacobian_std": J.std(unbiased=False),
        "jacobian_min": J.min(),
        "kappa_mean": kappa.mean(),
        "kappa_max": kappa.max(),
        "sigma_max_mean": sigma.mean(),
        "sigma_max_max": sigma.max(),
        "log_sigma_max_mean": log_sigma.mean(),
        "log_sigma_max_max": log_sigma.max(),
        "gamma_abs_mean": gfb.abs().mean(),
        "gamma_abs_max": gfb.abs().max(),
        "z_mean": z.mean(),
        "z_std": z.std(unbiased=False),
    }
    result = dict(zip(stats, torch.stack(list(stats.values())).tolist()))
    result["sample_count"] = J.numel()
    return result


def pool_so4_geometry(layers: list[dict[str, float]]) -> dict[str, float]:
    """Pool generator samples, including between-layer variance and global extrema."""
    if not layers:
        return {}
    pooled = {}
    for key in layers[0]:
        if key.endswith("_count"):
            pooled[key] = sum(row[key] for row in layers)
        elif key.endswith("_min"):
            pooled[key] = min(row[key] for row in layers)
        elif key.endswith("_max"):
            pooled[key] = max(row[key] for row in layers)
        elif not key.endswith("_std"):
            weight = "active_count" if key.startswith("compat_") else "sample_count"
            total = sum(row[weight] for row in layers)
            pooled[key] = sum(row[key] * row[weight] for row in layers) / max(total, 1)
    for name in ("jacobian", "z"):
        mean, std = name + "_mean", name + "_std"
        variance = sum(
            row["sample_count"] * (row[std] ** 2 + (row[mean] - pooled[mean]) ** 2)
            for row in layers
        ) / pooled["sample_count"]
        pooled[std] = math.sqrt(variance)
    return pooled

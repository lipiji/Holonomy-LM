"""Flash-Holonomy V3: Register-Unrolled 4x4 Block-Rotation Triton CUDA & Exact Factored PyTorch Kernels
for Dual-Fiber Multi-Block Non-Abelian O(d_k) Gauge-Memory (d_k = 4 * r, e.g. d_k = 16 = 4 x Spin(4)).

Key V3 Systems Breakthroughs over V2:
  1. ZERO-FREE Register-Unrolled 4x4 Block Rotation (NO 75%-zero dense 16x16 tl.dot!):
     - Splits H into 4 register tiles (H0, H1, H2, H3) each of shape (r, DV_PAD).
     - Exact 4x4 block-diagonal Spin(4)^r rotation takes ONLY 16 scalar*vector FMAs instead of
       a dense 16x16 @ 16x64 matmul -> 4.0x fewer rotation FLOPs, ZERO MMA layout shuffles,
       lower register pressure, and supports ANY power-of-2 d_k >= 4 (4, 8, 16, 32)!
  2. Native Dual-Fiber Zero-Skip Dispatch:
     - When R covers only the last m_rot heads (R.shape[2] < m), the first m_stat = m - m_rot
       Static Gauge-Invariant Memory heads execute on the dedicated zero-rotation kernel
       (zero rotation registers, zero rotation bandwidth!), while the m_rot Holonomy heads
       execute on the register-unrolled 4x4 Spin(4) kernel.
  3. Chunk-Checkpointed O(T) Exact Analytical Reverse-Adjoint Backward:
     - Saves H only once every C=32 tokens (~32x less VRAM than dense state storage).
     - Recomputes intra-chunk states in tiny L2-resident scratch for bit-exact O(T) gradients.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_HAS_TRITON = False
try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None      # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 1. Exact Factored O(d_k * d_v) PyTorch Engine (Chunk-Checkpointed Adjoint)
# ---------------------------------------------------------------------------

def _step_forward_torch(
    H: torch.Tensor,         # (BM, dk, dv)
    q: torch.Tensor,         # (BM, dk)
    k: torch.Tensor,         # (BM, dk)
    v: torch.Tensor,         # (BM, dv)
    alpha: torch.Tensor,     # (BM, 1, 1)
    beta: torch.Tensor,      # (BM, 1, 1)
    gamma: torch.Tensor,     # (BM, 1, 1)
    R: torch.Tensor | None,  # (BM, r, 4, 4) or None
    use_beta: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single exact O(dk * dv) factored step."""
    BM, dk, dv = H.shape
    if use_beta:
        u = torch.einsum("bk,bkv->bv", k, H)
        H_tilde = H - beta * (k.unsqueeze(-1) * u.unsqueeze(-2))
    else:
        H_tilde = H

    if R is not None:
        r = dk // 4
        H_rot = alpha * torch.matmul(R, H_tilde.view(BM, r, 4, dv)).view(BM, dk, dv)
    else:
        H_rot = alpha * H_tilde

    H_next = H_rot + gamma * (k.unsqueeze(-1) * v.unsqueeze(-2))
    y = torch.einsum("bk,bkv->bv", q, H_next)
    return H_next, y


class _FactoredHolonomyTorchFn(torch.autograd.Function):
    """Exact chunk-checkpointed O(dk * dv) factored forward & analytical adjoint backward."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,             # (B, T, m, dk)
        k: torch.Tensor,             # (B, T, m, dk)
        v: torch.Tensor,             # (B, T, m, dv)
        alpha: torch.Tensor,         # (B, T, m)
        beta: torch.Tensor | None,   # (B, T, m) or None
        gamma: torch.Tensor,         # (B, T, m)
        R: torch.Tensor | None,      # (B, T, m, r, 4, 4) or None
        H_init: torch.Tensor | None, # (B, m, dk, dv) or None
        chunk_size: int,
    ):
        orig_dtype = v.dtype
        B, T, m, dk = q.shape
        dv = v.shape[-1]
        BM = B * m
        use_beta = beta is not None
        use_rot = R is not None
        C = chunk_size
        n_chunks = (T + C - 1) // C

        with torch.no_grad():
            qf = q.float().permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            kf = k.float().permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            vf = v.float().permute(0, 2, 1, 3).reshape(BM, T, dv).contiguous()
            af = alpha.float().permute(0, 2, 1).reshape(BM, T, 1, 1).contiguous()
            gf = gamma.float().permute(0, 2, 1).reshape(BM, T, 1, 1).contiguous()
            bf = beta.float().permute(0, 2, 1).reshape(BM, T, 1, 1).contiguous() if use_beta else None
            r = dk // 4
            Rf = R.float().permute(0, 2, 1, 3, 4, 5).reshape(BM, T, r, 4, 4).contiguous() if use_rot else None

            H = (
                H_init.float().reshape(BM, dk, dv).clone()
                if H_init is not None
                else torch.zeros(BM, dk, dv, device=q.device, dtype=torch.float32)
            )
            H_ckpts = torch.empty(BM, n_chunks, dk, dv, device=q.device, dtype=torch.float32)
            Y = torch.empty(BM, T, dv, device=q.device, dtype=torch.float32)

            for c in range(n_chunks):
                H_ckpts[:, c] = H
                t0 = c * C
                t1 = min(T, t0 + C)
                for t in range(t0, t1):
                    H, y_t = _step_forward_torch(
                        H,
                        qf[:, t],
                        kf[:, t],
                        vf[:, t],
                        af[:, t],
                        bf[:, t] if bf is not None else af[:, t],
                        gf[:, t],
                        Rf[:, t] if Rf is not None else None,
                        use_beta,
                    )
                    Y[:, t] = y_t

            Y_out = Y.reshape(B, m, T, dv).permute(0, 2, 1, 3).to(orig_dtype)
            H_final_out = H.reshape(B, m, dk, dv).to(orig_dtype)
            H_prev_out = H_ckpts.reshape(B, m, n_chunks, dk, dv).permute(0, 2, 1, 3, 4).to(orig_dtype)

        ctx.save_for_backward(
            q,
            k,
            v,
            alpha,
            beta if use_beta else q.new_empty(0),
            gamma,
            R if use_rot else q.new_empty(0),
            H_ckpts.to(orig_dtype),
        )
        ctx.use_beta = use_beta
        ctx.use_rot = use_rot
        ctx.has_init = H_init is not None
        ctx.chunk_size = C
        return Y_out, H_final_out, H_prev_out

    @staticmethod
    def backward(ctx, dY_out: torch.Tensor, dH_final: torch.Tensor, dH_prev: torch.Tensor):
        q, k, v, alpha, beta_s, gamma, R_s, H_ckpts_s = ctx.saved_tensors
        orig_dtype = v.dtype
        B, T, m, dk = q.shape
        dv = v.shape[-1]
        BM = B * m
        r = dk // 4
        C = ctx.chunk_size
        n_chunks = H_ckpts_s.shape[1]

        with torch.no_grad():
            qf = q.float().permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            kf = k.float().permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            vf = v.float().permute(0, 2, 1, 3).reshape(BM, T, dv).contiguous()
            af = alpha.float().permute(0, 2, 1).reshape(BM, T, 1, 1).contiguous()
            gf = gamma.float().permute(0, 2, 1).reshape(BM, T, 1, 1).contiguous()
            bf = beta_s.float().permute(0, 2, 1).reshape(BM, T, 1, 1).contiguous() if ctx.use_beta else None
            Rf = R_s.float().permute(0, 2, 1, 3, 4, 5).reshape(BM, T, r, 4, 4).contiguous() if ctx.use_rot else None
            H_ckpts = H_ckpts_s.float()

            dYf = dY_out.float().permute(0, 2, 1, 3).reshape(BM, T, dv).contiguous()
            dH = (
                dH_final.float().reshape(BM, dk, dv).clone()
                if dH_final is not None
                else torch.zeros(BM, dk, dv, device=q.device, dtype=torch.float32)
            )
            dH_prev_f = (
                dH_prev.float().permute(0, 2, 1, 3, 4).reshape(BM, n_chunks, dk, dv)
                if dH_prev is not None
                else None
            )

            dq = torch.empty_like(qf)
            dk_g = torch.empty_like(kf)
            dv_g = torch.empty_like(vf)
            da = torch.empty(BM, T, device=q.device, dtype=torch.float32)
            dg = torch.empty(BM, T, device=q.device, dtype=torch.float32)
            db = torch.empty(BM, T, device=q.device, dtype=torch.float32) if ctx.use_beta else None
            dR = torch.empty_like(Rf) if ctx.use_rot else None
            H_buf = torch.empty(BM, C, dk, dv, device=q.device, dtype=torch.float32)

            for c in range(n_chunks - 1, -1, -1):
                t0 = c * C
                t1 = min(T, t0 + C)
                clen = t1 - t0

                H_cur = H_ckpts[:, c]
                for local_t in range(clen):
                    t = t0 + local_t
                    H_buf[:, local_t] = H_cur
                    H_cur, _ = _step_forward_torch(
                        H_cur,
                        qf[:, t],
                        kf[:, t],
                        vf[:, t],
                        af[:, t],
                        bf[:, t] if bf is not None else af[:, t],
                        gf[:, t],
                        Rf[:, t] if Rf is not None else None,
                        ctx.use_beta,
                    )

                for local_t in range(clen - 1, -1, -1):
                    t = t0 + local_t
                    H_prev_t = H_buf[:, local_t]
                    qt = qf[:, t]
                    kt = kf[:, t]
                    vt = vf[:, t]
                    at = af[:, t]
                    gt = gf[:, t]
                    dyt = dYf[:, t]

                    if ctx.use_beta:
                        bt = bf[:, t]
                        ut = torch.einsum("bk,bkv->bv", kt, H_prev_t)
                        H_tilde = H_prev_t - bt * (kt.unsqueeze(-1) * ut.unsqueeze(-2))
                    else:
                        bt = None
                        ut = None
                        H_tilde = H_prev_t

                    if ctx.use_rot:
                        Rt = Rf[:, t]
                        pt = torch.matmul(Rt, H_tilde.view(BM, r, 4, dv)).view(BM, dk, dv)
                        H_t = at * pt + gt * (kt.unsqueeze(-1) * vt.unsqueeze(-2))
                    else:
                        Rt = None
                        pt = H_tilde
                        H_t = at * pt + gt * (kt.unsqueeze(-1) * vt.unsqueeze(-2))

                    dq[:, t] = torch.einsum("bkv,bv->bk", H_t, dyt)
                    dH = dH + qt.unsqueeze(-1) * dyt.unsqueeze(-2)

                    dH_v = torch.einsum("bkv,bv->bk", dH, vt)
                    dH_k = torch.einsum("bkv,bk->bv", dH, kt)
                    dg[:, t] = (kt * dH_v).sum(dim=-1)
                    dv_g[:, t] = gt.squeeze(-1) * dH_k
                    dk_t = gt.squeeze(-1) * dH_v

                    da[:, t] = (dH * pt).sum(dim=(-1, -2))
                    if ctx.use_rot:
                        dH_blk = dH.view(BM, r, 4, dv)
                        Ht_blk = H_tilde.view(BM, r, 4, dv)
                        dR[:, t] = at.unsqueeze(-1) * torch.matmul(dH_blk, Ht_blk.transpose(-1, -2))
                        dH_tilde = at * torch.matmul(Rt.transpose(-1, -2), dH_blk).view(BM, dk, dv)
                    else:
                        dH_tilde = at * dH

                    if ctx.use_beta:
                        zt = torch.einsum("bkv,bk->bv", dH_tilde, kt)
                        wt = torch.einsum("bkv,bv->bk", dH_tilde, ut)
                        Hz = torch.einsum("bkv,bv->bk", H_prev_t, zt)
                        db[:, t] = -(zt * ut).sum(dim=-1)
                        dk_t = dk_t - bt.squeeze(-1) * (wt + Hz)
                        dH = dH_tilde - bt * (kt.unsqueeze(-1) * zt.unsqueeze(-2))
                    else:
                        dH = dH_tilde

                    dk_g[:, t] = dk_t

                if dH_prev_f is not None:
                    dH = dH + dH_prev_f[:, c]

            dq_out = dq.reshape(B, m, T, dk).permute(0, 2, 1, 3).to(orig_dtype)
            dk_out = dk_g.reshape(B, m, T, dk).permute(0, 2, 1, 3).to(orig_dtype)
            dv_out = dv_g.reshape(B, m, T, dv).permute(0, 2, 1, 3).to(orig_dtype)
            da_out = da.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype)
            db_out = db.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype) if ctx.use_beta else None
            dg_out = dg.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype)
            dR_out = dR.reshape(B, m, T, r, 4, 4).permute(0, 2, 1, 3, 4, 5).to(orig_dtype) if ctx.use_rot else None
            dH_init_out = dH.reshape(B, m, dk, dv).to(orig_dtype) if ctx.has_init else None

        return dq_out, dk_out, dv_out, da_out, db_out, dg_out, dR_out, dH_init_out, None


# ---------------------------------------------------------------------------
# 2. Fused Triton CUDA Kernels:
#    (A) Zero-Rotation Static Memory Fiber Kernel (DeltaNet / Mamba / Static Heads)
#    (B) Register-Unrolled 4x4 Spin(4)^r Holonomy Fiber Kernel (4x fewer FLOPs, ZERO tl.dot!)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    # ---- (A) Ultra-Fast Static / No-Rotation Kernels (DeltaNet, Mamba, Static Fiber Heads) ----

    @triton.jit
    def _triton_norot_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, BETA_ptr, G_ptr,
        H0_ptr, Y_ptr, HF_ptr, HCKPT_ptr,
        T,
        DK: tl.constexpr,
        DV: tl.constexpr,
        DV_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        USE_BETA: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_k = tl.arange(0, DK)
        offs_v = tl.arange(0, DV_PAD)
        v_mask = offs_v < DV
        kv_mask = v_mask[None, :]

        if HAS_INIT:
            H = tl.load(
                H0_ptr + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                mask=kv_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            H = tl.zeros((DK, DV_PAD), dtype=tl.float32)

        qk_base = pid * T * DK
        v_base = pid * T * DV
        s_base = pid * T
        ckpt_base = pid * N_CHUNKS * DK * DV

        for t in range(T):
            if (t % CHUNK) == 0:
                c_idx = t // CHUNK
                tl.store(
                    HCKPT_ptr + ckpt_base + c_idx * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                    H,
                    mask=kv_mask,
                )

            qt = tl.load(Q_ptr + qk_base + t * DK + offs_k).to(tl.float32)
            kt = tl.load(K_ptr + qk_base + t * DK + offs_k).to(tl.float32)
            vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
            at = tl.load(A_ptr + s_base + t).to(tl.float32)
            gt = tl.load(G_ptr + s_base + t).to(tl.float32)

            if USE_BETA:
                bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                u = tl.sum(H * kt[:, None], axis=0)
                H_tilde = H - bt * kt[:, None] * u[None, :]
            else:
                H_tilde = H

            H = at * H_tilde + gt * kt[:, None] * vt[None, :]
            yt = tl.sum(H * qt[:, None], axis=0)
            tl.store(Y_ptr + v_base + t * DV + offs_v, yt, mask=v_mask)

        tl.store(HF_ptr + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :], H, mask=kv_mask)

    @triton.jit
    def _triton_norot_bwd_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, BETA_ptr, G_ptr,
        HCKPT_ptr, HBUF_ptr, DY_ptr, DHF_ptr, DHPREV_ptr,
        DQ_ptr, DK_ptr, DV_ptr, DA_ptr, DBETA_ptr, DG_ptr, DH0_ptr,
        T,
        DK: tl.constexpr,
        DV: tl.constexpr,
        DV_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        USE_BETA: tl.constexpr,
        HAS_INIT: tl.constexpr,
        HAS_DHF: tl.constexpr,
        HAS_DHPREV: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_k = tl.arange(0, DK)
        offs_v = tl.arange(0, DV_PAD)
        v_mask = offs_v < DV
        kv_mask = v_mask[None, :]

        qk_base = pid * T * DK
        v_base = pid * T * DV
        s_base = pid * T
        ckpt_base = pid * N_CHUNKS * DK * DV
        buf_base = pid * CHUNK * DK * DV

        if HAS_DHF:
            dH = tl.load(
                DHF_ptr + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                mask=kv_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            dH = tl.zeros((DK, DV_PAD), dtype=tl.float32)

        for rev_c in range(N_CHUNKS):
            c = N_CHUNKS - 1 - rev_c
            t0 = c * CHUNK
            t1 = tl.minimum(T, t0 + CHUNK)
            clen = t1 - t0

            H_cur = tl.load(
                HCKPT_ptr + ckpt_base + c * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                mask=kv_mask,
                other=0.0,
            ).to(tl.float32)

            for lt in range(CHUNK):
                if lt < clen:
                    t = t0 + lt
                    tl.store(
                        HBUF_ptr + buf_base + lt * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                        H_cur,
                        mask=kv_mask,
                    )
                    kt = tl.load(K_ptr + qk_base + t * DK + offs_k).to(tl.float32)
                    vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                    at = tl.load(A_ptr + s_base + t).to(tl.float32)
                    gt = tl.load(G_ptr + s_base + t).to(tl.float32)
                    if USE_BETA:
                        bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                        u = tl.sum(H_cur * kt[:, None], axis=0)
                        Ht = H_cur - bt * kt[:, None] * u[None, :]
                    else:
                        Ht = H_cur
                    H_cur = at * Ht + gt * kt[:, None] * vt[None, :]

            for rev_lt in range(CHUNK):
                lt = CHUNK - 1 - rev_lt
                if lt < clen:
                    t = t0 + lt
                    H_prev_t = tl.load(
                        HBUF_ptr + buf_base + lt * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                        mask=kv_mask,
                        other=0.0,
                    ).to(tl.float32)
                    qt = tl.load(Q_ptr + qk_base + t * DK + offs_k).to(tl.float32)
                    kt = tl.load(K_ptr + qk_base + t * DK + offs_k).to(tl.float32)
                    vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                    at = tl.load(A_ptr + s_base + t).to(tl.float32)
                    gt = tl.load(G_ptr + s_base + t).to(tl.float32)
                    dyt = tl.load(DY_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)

                    if USE_BETA:
                        bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                        ut = tl.sum(H_prev_t * kt[:, None], axis=0)
                        H_tilde = H_prev_t - bt * kt[:, None] * ut[None, :]
                    else:
                        bt = 0.0
                        ut = tl.zeros((DV_PAD,), dtype=tl.float32)
                        H_tilde = H_prev_t

                    H_t = at * H_tilde + gt * kt[:, None] * vt[None, :]

                    dqt = tl.sum(H_t * dyt[None, :], axis=1)
                    tl.store(DQ_ptr + qk_base + t * DK + offs_k, dqt)
                    dH = dH + qt[:, None] * dyt[None, :]

                    dH_v = tl.sum(dH * vt[None, :], axis=1)
                    dH_k = tl.sum(dH * kt[:, None], axis=0)
                    dgt = tl.sum(kt * dH_v, axis=0)
                    tl.store(DG_ptr + s_base + t, dgt)
                    tl.store(DV_ptr + v_base + t * DV + offs_v, gt * dH_k, mask=v_mask)
                    dk_t = gt * dH_v

                    dat = tl.sum(tl.sum(dH * H_tilde, axis=1), axis=0)
                    tl.store(DA_ptr + s_base + t, dat)
                    dH_tilde = at * dH

                    if USE_BETA:
                        zt = tl.sum(dH_tilde * kt[:, None], axis=0)
                        wt = tl.sum(dH_tilde * ut[None, :], axis=1)
                        Hz = tl.sum(H_prev_t * zt[None, :], axis=1)
                        dbt = -tl.sum(zt * ut, axis=0)
                        tl.store(DBETA_ptr + s_base + t, dbt)
                        dk_t = dk_t - bt * (wt + Hz)
                        dH = dH_tilde - bt * kt[:, None] * zt[None, :]
                    else:
                        dH = dH_tilde

                    tl.store(DK_ptr + qk_base + t * DK + offs_k, dk_t)

            if HAS_DHPREV:
                dH_p = tl.load(
                    DHPREV_ptr + ckpt_base + c * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                    mask=kv_mask,
                    other=0.0,
                ).to(tl.float32)
                dH = dH + dH_p

        if HAS_INIT:
            tl.store(DH0_ptr + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :], dH, mask=kv_mask)

    # ---- (B) Register-Unrolled 4x4 Block-Diagonal Spin(4)^r Holonomy Kernels (ZERO tl.dot!) ----

    @triton.jit
    def _triton_rot4_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, BETA_ptr, G_ptr, R_ptr,
        H0_ptr, Y_ptr, HF_ptr, HCKPT_ptr,
        T,
        DK: tl.constexpr,
        R_BLOCKS: tl.constexpr,
        DV: tl.constexpr,
        DV_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        USE_BETA: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        """Zero-free register-unrolled 4x4 block-diagonal O(d_k) forward kernel!
        Keeps 4 register tiles (H0, H1, H2, H3) of shape (R_BLOCKS, DV_PAD) -> exact 4x fewer rotation FLOPs
        than dense 16x16 tl.dot and ZERO MMA layout shuffles across all T steps.
        """
        pid = tl.program_id(0)
        offs_b = tl.arange(0, R_BLOCKS)
        offs_v = tl.arange(0, DV_PAD)
        v_mask = offs_v < DV
        bv_mask = v_mask[None, :]

        row0_off = (offs_b[:, None] * 4 + 0) * DV + offs_v[None, :]
        row1_off = (offs_b[:, None] * 4 + 1) * DV + offs_v[None, :]
        row2_off = (offs_b[:, None] * 4 + 2) * DV + offs_v[None, :]
        row3_off = (offs_b[:, None] * 4 + 3) * DV + offs_v[None, :]

        if HAS_INIT:
            hb = H0_ptr + pid * DK * DV
            H0 = tl.load(hb + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
            H1 = tl.load(hb + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
            H2 = tl.load(hb + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
            H3 = tl.load(hb + row3_off, mask=bv_mask, other=0.0).to(tl.float32)
        else:
            H0 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            H1 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            H2 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            H3 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)

        qk_base = pid * T * DK
        v_base = pid * T * DV
        s_base = pid * T
        r_base = pid * T * R_BLOCKS * 16
        ckpt_base = pid * N_CHUNKS * DK * DV

        for t in range(T):
            if (t % CHUNK) == 0:
                c_idx = t // CHUNK
                cp = HCKPT_ptr + ckpt_base + c_idx * DK * DV
                tl.store(cp + row0_off, H0, mask=bv_mask)
                tl.store(cp + row1_off, H1, mask=bv_mask)
                tl.store(cp + row2_off, H2, mask=bv_mask)
                tl.store(cp + row3_off, H3, mask=bv_mask)

            qp = Q_ptr + qk_base + t * DK + offs_b * 4
            kp = K_ptr + qk_base + t * DK + offs_b * 4
            q0 = tl.load(qp + 0).to(tl.float32)
            q1 = tl.load(qp + 1).to(tl.float32)
            q2 = tl.load(qp + 2).to(tl.float32)
            q3 = tl.load(qp + 3).to(tl.float32)
            k0 = tl.load(kp + 0).to(tl.float32)
            k1 = tl.load(kp + 1).to(tl.float32)
            k2 = tl.load(kp + 2).to(tl.float32)
            k3 = tl.load(kp + 3).to(tl.float32)

            vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
            at = tl.load(A_ptr + s_base + t).to(tl.float32)
            gt = tl.load(G_ptr + s_base + t).to(tl.float32)

            # 1. Full d_k-dim Householder / Delta-Rule Erasure coupling all R_BLOCKS blocks
            if USE_BETA:
                bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                u = tl.sum(H0 * k0[:, None] + H1 * k1[:, None] + H2 * k2[:, None] + H3 * k3[:, None], axis=0)
                bu = bt * u[None, :]
                t0 = H0 - k0[:, None] * bu
                t1 = H1 - k1[:, None] * bu
                t2 = H2 - k2[:, None] * bu
                t3 = H3 - k3[:, None] * bu
            else:
                t0 = H0
                t1 = H1
                t2 = H2
                t3 = H3

            # 2. Exact Zero-Free 4x4 Block-Diagonal Spin(4)^r Rotation in Registers (16 vector FMAs!)
            rp = R_ptr + r_base + t * R_BLOCKS * 16 + offs_b * 16
            r00 = tl.load(rp + 0).to(tl.float32)[:, None]
            r01 = tl.load(rp + 1).to(tl.float32)[:, None]
            r02 = tl.load(rp + 2).to(tl.float32)[:, None]
            r03 = tl.load(rp + 3).to(tl.float32)[:, None]
            r10 = tl.load(rp + 4).to(tl.float32)[:, None]
            r11 = tl.load(rp + 5).to(tl.float32)[:, None]
            r12 = tl.load(rp + 6).to(tl.float32)[:, None]
            r13 = tl.load(rp + 7).to(tl.float32)[:, None]
            r20 = tl.load(rp + 8).to(tl.float32)[:, None]
            r21 = tl.load(rp + 9).to(tl.float32)[:, None]
            r22 = tl.load(rp + 10).to(tl.float32)[:, None]
            r23 = tl.load(rp + 11).to(tl.float32)[:, None]
            r30 = tl.load(rp + 12).to(tl.float32)[:, None]
            r31 = tl.load(rp + 13).to(tl.float32)[:, None]
            r32 = tl.load(rp + 14).to(tl.float32)[:, None]
            r33 = tl.load(rp + 15).to(tl.float32)[:, None]

            p0 = r00 * t0 + r01 * t1 + r02 * t2 + r03 * t3
            p1 = r10 * t0 + r11 * t1 + r12 * t2 + r13 * t3
            p2 = r20 * t0 + r21 * t1 + r22 * t2 + r23 * t3
            p3 = r30 * t0 + r31 * t1 + r32 * t2 + r33 * t3

            # 3. Decay + Covariant Write
            gv = gt * vt[None, :]
            H0 = at * p0 + k0[:, None] * gv
            H1 = at * p1 + k1[:, None] * gv
            H2 = at * p2 + k2[:, None] * gv
            H3 = at * p3 + k3[:, None] * gv

            # 4. Query Readout
            yt = tl.sum(H0 * q0[:, None] + H1 * q1[:, None] + H2 * q2[:, None] + H3 * q3[:, None], axis=0)
            tl.store(Y_ptr + v_base + t * DV + offs_v, yt, mask=v_mask)

        hf = HF_ptr + pid * DK * DV
        tl.store(hf + row0_off, H0, mask=bv_mask)
        tl.store(hf + row1_off, H1, mask=bv_mask)
        tl.store(hf + row2_off, H2, mask=bv_mask)
        tl.store(hf + row3_off, H3, mask=bv_mask)

    @triton.jit
    def _triton_rot4_bwd_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, BETA_ptr, G_ptr, R_ptr,
        HCKPT_ptr, HBUF_ptr, DY_ptr, DHF_ptr, DHPREV_ptr,
        DQ_ptr, DK_ptr, DV_ptr, DA_ptr, DBETA_ptr, DG_ptr, DR_ptr, DH0_ptr,
        T,
        DK: tl.constexpr,
        R_BLOCKS: tl.constexpr,
        DV: tl.constexpr,
        DV_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        USE_BETA: tl.constexpr,
        HAS_INIT: tl.constexpr,
        HAS_DHF: tl.constexpr,
        HAS_DHPREV: tl.constexpr,
    ):
        """Strictly O(T) exact reverse-adjoint Triton backward kernel using unrolled 4x4 block FMAs."""
        pid = tl.program_id(0)
        offs_b = tl.arange(0, R_BLOCKS)
        offs_v = tl.arange(0, DV_PAD)
        v_mask = offs_v < DV
        bv_mask = v_mask[None, :]

        row0_off = (offs_b[:, None] * 4 + 0) * DV + offs_v[None, :]
        row1_off = (offs_b[:, None] * 4 + 1) * DV + offs_v[None, :]
        row2_off = (offs_b[:, None] * 4 + 2) * DV + offs_v[None, :]
        row3_off = (offs_b[:, None] * 4 + 3) * DV + offs_v[None, :]

        qk_base = pid * T * DK
        v_base = pid * T * DV
        s_base = pid * T
        r_base = pid * T * R_BLOCKS * 16
        ckpt_base = pid * N_CHUNKS * DK * DV
        buf_base = pid * CHUNK * DK * DV

        if HAS_DHF:
            dhp = DHF_ptr + pid * DK * DV
            dH0 = tl.load(dhp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
            dH1 = tl.load(dhp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
            dH2 = tl.load(dhp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
            dH3 = tl.load(dhp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)
        else:
            dH0 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            dH1 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            dH2 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            dH3 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)

        for rev_c in range(N_CHUNKS):
            c = N_CHUNKS - 1 - rev_c
            t0 = c * CHUNK
            t1 = tl.minimum(T, t0 + CHUNK)
            clen = t1 - t0

            # 1. Forward replay within chunk c (saves H_{t-1} in tiny L2-resident scratch HBUF)
            cp = HCKPT_ptr + ckpt_base + c * DK * DV
            Hc0 = tl.load(cp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
            Hc1 = tl.load(cp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
            Hc2 = tl.load(cp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
            Hc3 = tl.load(cp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

            for lt in range(CHUNK):
                if lt < clen:
                    t = t0 + lt
                    bp = HBUF_ptr + buf_base + lt * DK * DV
                    tl.store(bp + row0_off, Hc0, mask=bv_mask)
                    tl.store(bp + row1_off, Hc1, mask=bv_mask)
                    tl.store(bp + row2_off, Hc2, mask=bv_mask)
                    tl.store(bp + row3_off, Hc3, mask=bv_mask)

                    kp = K_ptr + qk_base + t * DK + offs_b * 4
                    k0 = tl.load(kp + 0).to(tl.float32)
                    k1 = tl.load(kp + 1).to(tl.float32)
                    k2 = tl.load(kp + 2).to(tl.float32)
                    k3 = tl.load(kp + 3).to(tl.float32)
                    vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                    at = tl.load(A_ptr + s_base + t).to(tl.float32)
                    gt = tl.load(G_ptr + s_base + t).to(tl.float32)

                    if USE_BETA:
                        bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                        u = tl.sum(Hc0 * k0[:, None] + Hc1 * k1[:, None] + Hc2 * k2[:, None] + Hc3 * k3[:, None], axis=0)
                        bu = bt * u[None, :]
                        Ht0 = Hc0 - k0[:, None] * bu
                        Ht1 = Hc1 - k1[:, None] * bu
                        Ht2 = Hc2 - k2[:, None] * bu
                        Ht3 = Hc3 - k3[:, None] * bu
                    else:
                        Ht0 = Hc0
                        Ht1 = Hc1
                        Ht2 = Hc2
                        Ht3 = Hc3

                    rp = R_ptr + r_base + t * R_BLOCKS * 16 + offs_b * 16
                    r00 = tl.load(rp + 0).to(tl.float32)[:, None]
                    r01 = tl.load(rp + 1).to(tl.float32)[:, None]
                    r02 = tl.load(rp + 2).to(tl.float32)[:, None]
                    r03 = tl.load(rp + 3).to(tl.float32)[:, None]
                    r10 = tl.load(rp + 4).to(tl.float32)[:, None]
                    r11 = tl.load(rp + 5).to(tl.float32)[:, None]
                    r12 = tl.load(rp + 6).to(tl.float32)[:, None]
                    r13 = tl.load(rp + 7).to(tl.float32)[:, None]
                    r20 = tl.load(rp + 8).to(tl.float32)[:, None]
                    r21 = tl.load(rp + 9).to(tl.float32)[:, None]
                    r22 = tl.load(rp + 10).to(tl.float32)[:, None]
                    r23 = tl.load(rp + 11).to(tl.float32)[:, None]
                    r30 = tl.load(rp + 12).to(tl.float32)[:, None]
                    r31 = tl.load(rp + 13).to(tl.float32)[:, None]
                    r32 = tl.load(rp + 14).to(tl.float32)[:, None]
                    r33 = tl.load(rp + 15).to(tl.float32)[:, None]

                    gv = gt * vt[None, :]
                    Hc0 = at * (r00 * Ht0 + r01 * Ht1 + r02 * Ht2 + r03 * Ht3) + k0[:, None] * gv
                    Hc1 = at * (r10 * Ht0 + r11 * Ht1 + r12 * Ht2 + r13 * Ht3) + k1[:, None] * gv
                    Hc2 = at * (r20 * Ht0 + r21 * Ht1 + r22 * Ht2 + r23 * Ht3) + k2[:, None] * gv
                    Hc3 = at * (r30 * Ht0 + r31 * Ht1 + r32 * Ht2 + r33 * Ht3) + k3[:, None] * gv

            # 2. Exact reverse adjoint pass across chunk c
            for rev_lt in range(CHUNK):
                lt = CHUNK - 1 - rev_lt
                if lt < clen:
                    t = t0 + lt
                    bp = HBUF_ptr + buf_base + lt * DK * DV
                    Hp0 = tl.load(bp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                    Hp1 = tl.load(bp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                    Hp2 = tl.load(bp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                    Hp3 = tl.load(bp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

                    qp = Q_ptr + qk_base + t * DK + offs_b * 4
                    kp = K_ptr + qk_base + t * DK + offs_b * 4
                    q0 = tl.load(qp + 0).to(tl.float32)
                    q1 = tl.load(qp + 1).to(tl.float32)
                    q2 = tl.load(qp + 2).to(tl.float32)
                    q3 = tl.load(qp + 3).to(tl.float32)
                    k0 = tl.load(kp + 0).to(tl.float32)
                    k1 = tl.load(kp + 1).to(tl.float32)
                    k2 = tl.load(kp + 2).to(tl.float32)
                    k3 = tl.load(kp + 3).to(tl.float32)

                    vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                    at = tl.load(A_ptr + s_base + t).to(tl.float32)
                    gt = tl.load(G_ptr + s_base + t).to(tl.float32)
                    dyt = tl.load(DY_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)

                    if USE_BETA:
                        bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                        ut = tl.sum(Hp0 * k0[:, None] + Hp1 * k1[:, None] + Hp2 * k2[:, None] + Hp3 * k3[:, None], axis=0)
                        bu = bt * ut[None, :]
                        Ht0 = Hp0 - k0[:, None] * bu
                        Ht1 = Hp1 - k1[:, None] * bu
                        Ht2 = Hp2 - k2[:, None] * bu
                        Ht3 = Hp3 - k3[:, None] * bu
                    else:
                        bt = 0.0
                        ut = tl.zeros((DV_PAD,), dtype=tl.float32)
                        Ht0 = Hp0
                        Ht1 = Hp1
                        Ht2 = Hp2
                        Ht3 = Hp3

                    rp = R_ptr + r_base + t * R_BLOCKS * 16 + offs_b * 16
                    r00 = tl.load(rp + 0).to(tl.float32)[:, None]
                    r01 = tl.load(rp + 1).to(tl.float32)[:, None]
                    r02 = tl.load(rp + 2).to(tl.float32)[:, None]
                    r03 = tl.load(rp + 3).to(tl.float32)[:, None]
                    r10 = tl.load(rp + 4).to(tl.float32)[:, None]
                    r11 = tl.load(rp + 5).to(tl.float32)[:, None]
                    r12 = tl.load(rp + 6).to(tl.float32)[:, None]
                    r13 = tl.load(rp + 7).to(tl.float32)[:, None]
                    r20 = tl.load(rp + 8).to(tl.float32)[:, None]
                    r21 = tl.load(rp + 9).to(tl.float32)[:, None]
                    r22 = tl.load(rp + 10).to(tl.float32)[:, None]
                    r23 = tl.load(rp + 11).to(tl.float32)[:, None]
                    r30 = tl.load(rp + 12).to(tl.float32)[:, None]
                    r31 = tl.load(rp + 13).to(tl.float32)[:, None]
                    r32 = tl.load(rp + 14).to(tl.float32)[:, None]
                    r33 = tl.load(rp + 15).to(tl.float32)[:, None]

                    p0 = r00 * Ht0 + r01 * Ht1 + r02 * Ht2 + r03 * Ht3
                    p1 = r10 * Ht0 + r11 * Ht1 + r12 * Ht2 + r13 * Ht3
                    p2 = r20 * Ht0 + r21 * Ht1 + r22 * Ht2 + r23 * Ht3
                    p3 = r30 * Ht0 + r31 * Ht1 + r32 * Ht2 + r33 * Ht3

                    gv = gt * vt[None, :]
                    H0_t = at * p0 + k0[:, None] * gv
                    H1_t = at * p1 + k1[:, None] * gv
                    H2_t = at * p2 + k2[:, None] * gv
                    H3_t = at * p3 + k3[:, None] * gv

                    # (a) Readout y_t = q_t^T @ H_t
                    dqp = DQ_ptr + qk_base + t * DK + offs_b * 4
                    tl.store(dqp + 0, tl.sum(H0_t * dyt[None, :], axis=1))
                    tl.store(dqp + 1, tl.sum(H1_t * dyt[None, :], axis=1))
                    tl.store(dqp + 2, tl.sum(H2_t * dyt[None, :], axis=1))
                    tl.store(dqp + 3, tl.sum(H3_t * dyt[None, :], axis=1))

                    dH0 = dH0 + q0[:, None] * dyt[None, :]
                    dH1 = dH1 + q1[:, None] * dyt[None, :]
                    dH2 = dH2 + q2[:, None] * dyt[None, :]
                    dH3 = dH3 + q3[:, None] * dyt[None, :]

                    # (b) Write + gamma_t * k_t @ v_t^T
                    dHv0 = tl.sum(dH0 * vt[None, :], axis=1)
                    dHv1 = tl.sum(dH1 * vt[None, :], axis=1)
                    dHv2 = tl.sum(dH2 * vt[None, :], axis=1)
                    dHv3 = tl.sum(dH3 * vt[None, :], axis=1)
                    dHk = tl.sum(dH0 * k0[:, None] + dH1 * k1[:, None] + dH2 * k2[:, None] + dH3 * k3[:, None], axis=0)
                    dgt = tl.sum(k0 * dHv0 + k1 * dHv1 + k2 * dHv2 + k3 * dHv3, axis=0)
                    tl.store(DG_ptr + s_base + t, dgt)
                    tl.store(DV_ptr + v_base + t * DV + offs_v, gt * dHk, mask=v_mask)
                    dk0 = gt * dHv0
                    dk1 = gt * dHv1
                    dk2 = gt * dHv2
                    dk3 = gt * dHv3

                    # (c) Rotation + decay (dR_ij = at * sum_v dH_i * Ht_j; dHt_j = at * sum_i R_ij * dH_i)
                    dat = tl.sum(tl.sum(dH0 * p0 + dH1 * p1 + dH2 * p2 + dH3 * p3, axis=1), axis=0)
                    tl.store(DA_ptr + s_base + t, dat)

                    drp = DR_ptr + r_base + t * R_BLOCKS * 16 + offs_b * 16
                    tl.store(drp + 0, at * tl.sum(dH0 * Ht0, axis=1))
                    tl.store(drp + 1, at * tl.sum(dH0 * Ht1, axis=1))
                    tl.store(drp + 2, at * tl.sum(dH0 * Ht2, axis=1))
                    tl.store(drp + 3, at * tl.sum(dH0 * Ht3, axis=1))
                    tl.store(drp + 4, at * tl.sum(dH1 * Ht0, axis=1))
                    tl.store(drp + 5, at * tl.sum(dH1 * Ht1, axis=1))
                    tl.store(drp + 6, at * tl.sum(dH1 * Ht2, axis=1))
                    tl.store(drp + 7, at * tl.sum(dH1 * Ht3, axis=1))
                    tl.store(drp + 8, at * tl.sum(dH2 * Ht0, axis=1))
                    tl.store(drp + 9, at * tl.sum(dH2 * Ht1, axis=1))
                    tl.store(drp + 10, at * tl.sum(dH2 * Ht2, axis=1))
                    tl.store(drp + 11, at * tl.sum(dH2 * Ht3, axis=1))
                    tl.store(drp + 12, at * tl.sum(dH3 * Ht0, axis=1))
                    tl.store(drp + 13, at * tl.sum(dH3 * Ht1, axis=1))
                    tl.store(drp + 14, at * tl.sum(dH3 * Ht2, axis=1))
                    tl.store(drp + 15, at * tl.sum(dH3 * Ht3, axis=1))

                    dHt0 = at * (r00 * dH0 + r10 * dH1 + r20 * dH2 + r30 * dH3)
                    dHt1 = at * (r01 * dH0 + r11 * dH1 + r21 * dH2 + r31 * dH3)
                    dHt2 = at * (r02 * dH0 + r12 * dH1 + r22 * dH2 + r32 * dH3)
                    dHt3 = at * (r03 * dH0 + r13 * dH1 + r23 * dH2 + r33 * dH3)

                    # (d) Full d_k-dim Householder / Delta-Rule Erasure backward
                    if USE_BETA:
                        zt = tl.sum(dHt0 * k0[:, None] + dHt1 * k1[:, None] + dHt2 * k2[:, None] + dHt3 * k3[:, None], axis=0)
                        dbt = -tl.sum(zt * ut, axis=0)
                        tl.store(DBETA_ptr + s_base + t, dbt)

                        dk0 = dk0 - bt * (tl.sum(dHt0 * ut[None, :], axis=1) + tl.sum(Hp0 * zt[None, :], axis=1))
                        dk1 = dk1 - bt * (tl.sum(dHt1 * ut[None, :], axis=1) + tl.sum(Hp1 * zt[None, :], axis=1))
                        dk2 = dk2 - bt * (tl.sum(dHt2 * ut[None, :], axis=1) + tl.sum(Hp2 * zt[None, :], axis=1))
                        dk3 = dk3 - bt * (tl.sum(dHt3 * ut[None, :], axis=1) + tl.sum(Hp3 * zt[None, :], axis=1))

                        bz = bt * zt[None, :]
                        dH0 = dHt0 - k0[:, None] * bz
                        dH1 = dHt1 - k1[:, None] * bz
                        dH2 = dHt2 - k2[:, None] * bz
                        dH3 = dHt3 - k3[:, None] * bz
                    else:
                        dH0 = dHt0
                        dH1 = dHt1
                        dH2 = dHt2
                        dH3 = dHt3

                    dkp = DK_ptr + qk_base + t * DK + offs_b * 4
                    tl.store(dkp + 0, dk0)
                    tl.store(dkp + 1, dk1)
                    tl.store(dkp + 2, dk2)
                    tl.store(dkp + 3, dk3)

            if HAS_DHPREV:
                dp = DHPREV_ptr + ckpt_base + c * DK * DV
                dH0 = dH0 + tl.load(dp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                dH1 = dH1 + tl.load(dp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                dH2 = dH2 + tl.load(dp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                dH3 = dH3 + tl.load(dp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

        if HAS_INIT:
            dh0p = DH0_ptr + pid * DK * DV
            tl.store(dh0p + row0_off, dH0, mask=bv_mask)
            tl.store(dh0p + row1_off, dH1, mask=bv_mask)
            tl.store(dh0p + row2_off, dH2, mask=bv_mask)
            tl.store(dh0p + row3_off, dH3, mask=bv_mask)

    # ---- (C) Single-Launch Fused Dual-Fiber Kernels (ALL B*m blocks run in parallel across all SMs!) ----

    @triton.jit
    def _triton_dualfiber_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, BETA_ptr, G_ptr, R_ptr,
        H0_ptr, Y_ptr, HF_ptr, HCKPT_ptr,
        T,
        M_HEADS: tl.constexpr,
        M_STAT: tl.constexpr,
        M_ROT: tl.constexpr,
        DK: tl.constexpr,
        R_BLOCKS: tl.constexpr,
        DV: tl.constexpr,
        DV_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        USE_BETA: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        """Single-launch fused Dual-Fiber forward kernel:
        Static heads (h < M_STAT) skip rotation with ZERO warp divergence;
        Holonomy heads (h >= M_STAT) run unrolled 4x4 Spin(4)^r rotation IN PARALLEL on the remaining SMs!
        """
        pid = tl.program_id(0)
        b_idx = pid // M_HEADS
        h_idx = pid % M_HEADS
        is_rot = h_idx >= M_STAT
        r_pid = b_idx * M_ROT + tl.maximum(0, h_idx - M_STAT)

        offs_b = tl.arange(0, R_BLOCKS)
        offs_v = tl.arange(0, DV_PAD)
        v_mask = offs_v < DV
        bv_mask = v_mask[None, :]

        row0_off = (offs_b[:, None] * 4 + 0) * DV + offs_v[None, :]
        row1_off = (offs_b[:, None] * 4 + 1) * DV + offs_v[None, :]
        row2_off = (offs_b[:, None] * 4 + 2) * DV + offs_v[None, :]
        row3_off = (offs_b[:, None] * 4 + 3) * DV + offs_v[None, :]

        if HAS_INIT:
            hb = H0_ptr + pid * DK * DV
            H0 = tl.load(hb + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
            H1 = tl.load(hb + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
            H2 = tl.load(hb + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
            H3 = tl.load(hb + row3_off, mask=bv_mask, other=0.0).to(tl.float32)
        else:
            H0 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            H1 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            H2 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            H3 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)

        qk_base = pid * T * DK
        v_base = pid * T * DV
        s_base = pid * T
        r_base = r_pid * T * R_BLOCKS * 16
        ckpt_base = pid * N_CHUNKS * DK * DV

        if is_rot:
            for t in range(T):
                if (t % CHUNK) == 0:
                    c_idx = t // CHUNK
                    cp = HCKPT_ptr + ckpt_base + c_idx * DK * DV
                    tl.store(cp + row0_off, H0, mask=bv_mask)
                    tl.store(cp + row1_off, H1, mask=bv_mask)
                    tl.store(cp + row2_off, H2, mask=bv_mask)
                    tl.store(cp + row3_off, H3, mask=bv_mask)

                qp = Q_ptr + qk_base + t * DK + offs_b * 4
                kp = K_ptr + qk_base + t * DK + offs_b * 4
                q0 = tl.load(qp + 0).to(tl.float32)
                q1 = tl.load(qp + 1).to(tl.float32)
                q2 = tl.load(qp + 2).to(tl.float32)
                q3 = tl.load(qp + 3).to(tl.float32)
                k0 = tl.load(kp + 0).to(tl.float32)
                k1 = tl.load(kp + 1).to(tl.float32)
                k2 = tl.load(kp + 2).to(tl.float32)
                k3 = tl.load(kp + 3).to(tl.float32)
                vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                at = tl.load(A_ptr + s_base + t).to(tl.float32)
                gt = tl.load(G_ptr + s_base + t).to(tl.float32)

                if USE_BETA:
                    bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                    u = tl.sum(H0 * k0[:, None] + H1 * k1[:, None] + H2 * k2[:, None] + H3 * k3[:, None], axis=0)
                    bu = bt * u[None, :]
                    t0 = H0 - k0[:, None] * bu
                    t1 = H1 - k1[:, None] * bu
                    t2 = H2 - k2[:, None] * bu
                    t3 = H3 - k3[:, None] * bu
                else:
                    t0 = H0
                    t1 = H1
                    t2 = H2
                    t3 = H3

                rp = R_ptr + r_base + t * R_BLOCKS * 16 + offs_b * 16
                r00 = tl.load(rp + 0).to(tl.float32)[:, None]
                r01 = tl.load(rp + 1).to(tl.float32)[:, None]
                r02 = tl.load(rp + 2).to(tl.float32)[:, None]
                r03 = tl.load(rp + 3).to(tl.float32)[:, None]
                r10 = tl.load(rp + 4).to(tl.float32)[:, None]
                r11 = tl.load(rp + 5).to(tl.float32)[:, None]
                r12 = tl.load(rp + 6).to(tl.float32)[:, None]
                r13 = tl.load(rp + 7).to(tl.float32)[:, None]
                r20 = tl.load(rp + 8).to(tl.float32)[:, None]
                r21 = tl.load(rp + 9).to(tl.float32)[:, None]
                r22 = tl.load(rp + 10).to(tl.float32)[:, None]
                r23 = tl.load(rp + 11).to(tl.float32)[:, None]
                r30 = tl.load(rp + 12).to(tl.float32)[:, None]
                r31 = tl.load(rp + 13).to(tl.float32)[:, None]
                r32 = tl.load(rp + 14).to(tl.float32)[:, None]
                r33 = tl.load(rp + 15).to(tl.float32)[:, None]

                p0 = r00 * t0 + r01 * t1 + r02 * t2 + r03 * t3
                p1 = r10 * t0 + r11 * t1 + r12 * t2 + r13 * t3
                p2 = r20 * t0 + r21 * t1 + r22 * t2 + r23 * t3
                p3 = r30 * t0 + r31 * t1 + r32 * t2 + r33 * t3

                gv = gt * vt[None, :]
                H0 = at * p0 + k0[:, None] * gv
                H1 = at * p1 + k1[:, None] * gv
                H2 = at * p2 + k2[:, None] * gv
                H3 = at * p3 + k3[:, None] * gv

                yt = tl.sum(H0 * q0[:, None] + H1 * q1[:, None] + H2 * q2[:, None] + H3 * q3[:, None], axis=0)
                tl.store(Y_ptr + v_base + t * DV + offs_v, yt, mask=v_mask)
        else:
            for t in range(T):
                if (t % CHUNK) == 0:
                    c_idx = t // CHUNK
                    cp = HCKPT_ptr + ckpt_base + c_idx * DK * DV
                    tl.store(cp + row0_off, H0, mask=bv_mask)
                    tl.store(cp + row1_off, H1, mask=bv_mask)
                    tl.store(cp + row2_off, H2, mask=bv_mask)
                    tl.store(cp + row3_off, H3, mask=bv_mask)

                qp = Q_ptr + qk_base + t * DK + offs_b * 4
                kp = K_ptr + qk_base + t * DK + offs_b * 4
                q0 = tl.load(qp + 0).to(tl.float32)
                q1 = tl.load(qp + 1).to(tl.float32)
                q2 = tl.load(qp + 2).to(tl.float32)
                q3 = tl.load(qp + 3).to(tl.float32)
                k0 = tl.load(kp + 0).to(tl.float32)
                k1 = tl.load(kp + 1).to(tl.float32)
                k2 = tl.load(kp + 2).to(tl.float32)
                k3 = tl.load(kp + 3).to(tl.float32)
                vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                at = tl.load(A_ptr + s_base + t).to(tl.float32)
                gt = tl.load(G_ptr + s_base + t).to(tl.float32)

                if USE_BETA:
                    bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                    u = tl.sum(H0 * k0[:, None] + H1 * k1[:, None] + H2 * k2[:, None] + H3 * k3[:, None], axis=0)
                    bu = bt * u[None, :]
                    t0 = H0 - k0[:, None] * bu
                    t1 = H1 - k1[:, None] * bu
                    t2 = H2 - k2[:, None] * bu
                    t3 = H3 - k3[:, None] * bu
                else:
                    t0 = H0
                    t1 = H1
                    t2 = H2
                    t3 = H3

                gv = gt * vt[None, :]
                H0 = at * t0 + k0[:, None] * gv
                H1 = at * t1 + k1[:, None] * gv
                H2 = at * t2 + k2[:, None] * gv
                H3 = at * t3 + k3[:, None] * gv

                yt = tl.sum(H0 * q0[:, None] + H1 * q1[:, None] + H2 * q2[:, None] + H3 * q3[:, None], axis=0)
                tl.store(Y_ptr + v_base + t * DV + offs_v, yt, mask=v_mask)

        hf = HF_ptr + pid * DK * DV
        tl.store(hf + row0_off, H0, mask=bv_mask)
        tl.store(hf + row1_off, H1, mask=bv_mask)
        tl.store(hf + row2_off, H2, mask=bv_mask)
        tl.store(hf + row3_off, H3, mask=bv_mask)

    @triton.jit
    def _triton_dualfiber_bwd_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, BETA_ptr, G_ptr, R_ptr,
        HCKPT_ptr, HBUF_ptr, DY_ptr, DHF_ptr, DHPREV_ptr,
        DQ_ptr, DK_ptr, DV_ptr, DA_ptr, DBETA_ptr, DG_ptr, DR_ptr, DH0_ptr,
        T,
        M_HEADS: tl.constexpr,
        M_STAT: tl.constexpr,
        M_ROT: tl.constexpr,
        DK: tl.constexpr,
        R_BLOCKS: tl.constexpr,
        DV: tl.constexpr,
        DV_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        USE_BETA: tl.constexpr,
        HAS_INIT: tl.constexpr,
        HAS_DHF: tl.constexpr,
        HAS_DHPREV: tl.constexpr,
    ):
        """Single-launch fused Dual-Fiber O(T) reverse-adjoint backward kernel!"""
        pid = tl.program_id(0)
        b_idx = pid // M_HEADS
        h_idx = pid % M_HEADS
        is_rot = h_idx >= M_STAT
        r_pid = b_idx * M_ROT + tl.maximum(0, h_idx - M_STAT)

        offs_b = tl.arange(0, R_BLOCKS)
        offs_v = tl.arange(0, DV_PAD)
        v_mask = offs_v < DV
        bv_mask = v_mask[None, :]

        row0_off = (offs_b[:, None] * 4 + 0) * DV + offs_v[None, :]
        row1_off = (offs_b[:, None] * 4 + 1) * DV + offs_v[None, :]
        row2_off = (offs_b[:, None] * 4 + 2) * DV + offs_v[None, :]
        row3_off = (offs_b[:, None] * 4 + 3) * DV + offs_v[None, :]

        qk_base = pid * T * DK
        v_base = pid * T * DV
        s_base = pid * T
        r_base = r_pid * T * R_BLOCKS * 16
        ckpt_base = pid * N_CHUNKS * DK * DV
        buf_base = pid * CHUNK * DK * DV

        if HAS_DHF:
            dhp = DHF_ptr + pid * DK * DV
            dH0 = tl.load(dhp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
            dH1 = tl.load(dhp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
            dH2 = tl.load(dhp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
            dH3 = tl.load(dhp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)
        else:
            dH0 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            dH1 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            dH2 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            dH3 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)

        if is_rot:
            for rev_c in range(N_CHUNKS):
                c = N_CHUNKS - 1 - rev_c
                t0 = c * CHUNK
                t1 = tl.minimum(T, t0 + CHUNK)
                clen = t1 - t0

                cp = HCKPT_ptr + ckpt_base + c * DK * DV
                Hc0 = tl.load(cp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                Hc1 = tl.load(cp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                Hc2 = tl.load(cp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                Hc3 = tl.load(cp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

                for lt in range(CHUNK):
                    if lt < clen:
                        t = t0 + lt
                        bp = HBUF_ptr + buf_base + lt * DK * DV
                        tl.store(bp + row0_off, Hc0, mask=bv_mask)
                        tl.store(bp + row1_off, Hc1, mask=bv_mask)
                        tl.store(bp + row2_off, Hc2, mask=bv_mask)
                        tl.store(bp + row3_off, Hc3, mask=bv_mask)

                        kp = K_ptr + qk_base + t * DK + offs_b * 4
                        k0 = tl.load(kp + 0).to(tl.float32)
                        k1 = tl.load(kp + 1).to(tl.float32)
                        k2 = tl.load(kp + 2).to(tl.float32)
                        k3 = tl.load(kp + 3).to(tl.float32)
                        vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                        at = tl.load(A_ptr + s_base + t).to(tl.float32)
                        gt = tl.load(G_ptr + s_base + t).to(tl.float32)

                        if USE_BETA:
                            bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                            u = tl.sum(Hc0 * k0[:, None] + Hc1 * k1[:, None] + Hc2 * k2[:, None] + Hc3 * k3[:, None], axis=0)
                            bu = bt * u[None, :]
                            Ht0 = Hc0 - k0[:, None] * bu
                            Ht1 = Hc1 - k1[:, None] * bu
                            Ht2 = Hc2 - k2[:, None] * bu
                            Ht3 = Hc3 - k3[:, None] * bu
                        else:
                            Ht0 = Hc0
                            Ht1 = Hc1
                            Ht2 = Hc2
                            Ht3 = Hc3

                        rp = R_ptr + r_base + t * R_BLOCKS * 16 + offs_b * 16
                        r00 = tl.load(rp + 0).to(tl.float32)[:, None]
                        r01 = tl.load(rp + 1).to(tl.float32)[:, None]
                        r02 = tl.load(rp + 2).to(tl.float32)[:, None]
                        r03 = tl.load(rp + 3).to(tl.float32)[:, None]
                        r10 = tl.load(rp + 4).to(tl.float32)[:, None]
                        r11 = tl.load(rp + 5).to(tl.float32)[:, None]
                        r12 = tl.load(rp + 6).to(tl.float32)[:, None]
                        r13 = tl.load(rp + 7).to(tl.float32)[:, None]
                        r20 = tl.load(rp + 8).to(tl.float32)[:, None]
                        r21 = tl.load(rp + 9).to(tl.float32)[:, None]
                        r22 = tl.load(rp + 10).to(tl.float32)[:, None]
                        r23 = tl.load(rp + 11).to(tl.float32)[:, None]
                        r30 = tl.load(rp + 12).to(tl.float32)[:, None]
                        r31 = tl.load(rp + 13).to(tl.float32)[:, None]
                        r32 = tl.load(rp + 14).to(tl.float32)[:, None]
                        r33 = tl.load(rp + 15).to(tl.float32)[:, None]

                        gv = gt * vt[None, :]
                        Hc0 = at * (r00 * Ht0 + r01 * Ht1 + r02 * Ht2 + r03 * Ht3) + k0[:, None] * gv
                        Hc1 = at * (r10 * Ht0 + r11 * Ht1 + r12 * Ht2 + r13 * Ht3) + k1[:, None] * gv
                        Hc2 = at * (r20 * Ht0 + r21 * Ht1 + r22 * Ht2 + r23 * Ht3) + k2[:, None] * gv
                        Hc3 = at * (r30 * Ht0 + r31 * Ht1 + r32 * Ht2 + r33 * Ht3) + k3[:, None] * gv

                for rev_lt in range(CHUNK):
                    lt = CHUNK - 1 - rev_lt
                    if lt < clen:
                        t = t0 + lt
                        bp = HBUF_ptr + buf_base + lt * DK * DV
                        Hp0 = tl.load(bp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                        Hp1 = tl.load(bp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                        Hp2 = tl.load(bp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                        Hp3 = tl.load(bp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

                        qp = Q_ptr + qk_base + t * DK + offs_b * 4
                        kp = K_ptr + qk_base + t * DK + offs_b * 4
                        q0 = tl.load(qp + 0).to(tl.float32)
                        q1 = tl.load(qp + 1).to(tl.float32)
                        q2 = tl.load(qp + 2).to(tl.float32)
                        q3 = tl.load(qp + 3).to(tl.float32)
                        k0 = tl.load(kp + 0).to(tl.float32)
                        k1 = tl.load(kp + 1).to(tl.float32)
                        k2 = tl.load(kp + 2).to(tl.float32)
                        k3 = tl.load(kp + 3).to(tl.float32)
                        vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                        at = tl.load(A_ptr + s_base + t).to(tl.float32)
                        gt = tl.load(G_ptr + s_base + t).to(tl.float32)
                        dyt = tl.load(DY_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)

                        if USE_BETA:
                            bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                            ut = tl.sum(Hp0 * k0[:, None] + Hp1 * k1[:, None] + Hp2 * k2[:, None] + Hp3 * k3[:, None], axis=0)
                            bu = bt * ut[None, :]
                            Ht0 = Hp0 - k0[:, None] * bu
                            Ht1 = Hp1 - k1[:, None] * bu
                            Ht2 = Hp2 - k2[:, None] * bu
                            Ht3 = Hp3 - k3[:, None] * bu
                        else:
                            bt = 0.0
                            ut = tl.zeros((DV_PAD,), dtype=tl.float32)
                            Ht0 = Hp0
                            Ht1 = Hp1
                            Ht2 = Hp2
                            Ht3 = Hp3

                        rp = R_ptr + r_base + t * R_BLOCKS * 16 + offs_b * 16
                        r00 = tl.load(rp + 0).to(tl.float32)[:, None]
                        r01 = tl.load(rp + 1).to(tl.float32)[:, None]
                        r02 = tl.load(rp + 2).to(tl.float32)[:, None]
                        r03 = tl.load(rp + 3).to(tl.float32)[:, None]
                        r10 = tl.load(rp + 4).to(tl.float32)[:, None]
                        r11 = tl.load(rp + 5).to(tl.float32)[:, None]
                        r12 = tl.load(rp + 6).to(tl.float32)[:, None]
                        r13 = tl.load(rp + 7).to(tl.float32)[:, None]
                        r20 = tl.load(rp + 8).to(tl.float32)[:, None]
                        r21 = tl.load(rp + 9).to(tl.float32)[:, None]
                        r22 = tl.load(rp + 10).to(tl.float32)[:, None]
                        r23 = tl.load(rp + 11).to(tl.float32)[:, None]
                        r30 = tl.load(rp + 12).to(tl.float32)[:, None]
                        r31 = tl.load(rp + 13).to(tl.float32)[:, None]
                        r32 = tl.load(rp + 14).to(tl.float32)[:, None]
                        r33 = tl.load(rp + 15).to(tl.float32)[:, None]

                        p0 = r00 * Ht0 + r01 * Ht1 + r02 * Ht2 + r03 * Ht3
                        p1 = r10 * Ht0 + r11 * Ht1 + r12 * Ht2 + r13 * Ht3
                        p2 = r20 * Ht0 + r21 * Ht1 + r22 * Ht2 + r23 * Ht3
                        p3 = r30 * Ht0 + r31 * Ht1 + r32 * Ht2 + r33 * Ht3

                        gv = gt * vt[None, :]
                        H0_t = at * p0 + k0[:, None] * gv
                        H1_t = at * p1 + k1[:, None] * gv
                        H2_t = at * p2 + k2[:, None] * gv
                        H3_t = at * p3 + k3[:, None] * gv

                        dqp = DQ_ptr + qk_base + t * DK + offs_b * 4
                        tl.store(dqp + 0, tl.sum(H0_t * dyt[None, :], axis=1))
                        tl.store(dqp + 1, tl.sum(H1_t * dyt[None, :], axis=1))
                        tl.store(dqp + 2, tl.sum(H2_t * dyt[None, :], axis=1))
                        tl.store(dqp + 3, tl.sum(H3_t * dyt[None, :], axis=1))

                        dH0 = dH0 + q0[:, None] * dyt[None, :]
                        dH1 = dH1 + q1[:, None] * dyt[None, :]
                        dH2 = dH2 + q2[:, None] * dyt[None, :]
                        dH3 = dH3 + q3[:, None] * dyt[None, :]

                        dHv0 = tl.sum(dH0 * vt[None, :], axis=1)
                        dHv1 = tl.sum(dH1 * vt[None, :], axis=1)
                        dHv2 = tl.sum(dH2 * vt[None, :], axis=1)
                        dHv3 = tl.sum(dH3 * vt[None, :], axis=1)
                        dHk = tl.sum(dH0 * k0[:, None] + dH1 * k1[:, None] + dH2 * k2[:, None] + dH3 * k3[:, None], axis=0)
                        dgt = tl.sum(k0 * dHv0 + k1 * dHv1 + k2 * dHv2 + k3 * dHv3, axis=0)
                        tl.store(DG_ptr + s_base + t, dgt)
                        tl.store(DV_ptr + v_base + t * DV + offs_v, gt * dHk, mask=v_mask)
                        dk0 = gt * dHv0
                        dk1 = gt * dHv1
                        dk2 = gt * dHv2
                        dk3 = gt * dHv3

                        dat = tl.sum(tl.sum(dH0 * p0 + dH1 * p1 + dH2 * p2 + dH3 * p3, axis=1), axis=0)
                        tl.store(DA_ptr + s_base + t, dat)

                        drp = DR_ptr + r_base + t * R_BLOCKS * 16 + offs_b * 16
                        tl.store(drp + 0, at * tl.sum(dH0 * Ht0, axis=1))
                        tl.store(drp + 1, at * tl.sum(dH0 * Ht1, axis=1))
                        tl.store(drp + 2, at * tl.sum(dH0 * Ht2, axis=1))
                        tl.store(drp + 3, at * tl.sum(dH0 * Ht3, axis=1))
                        tl.store(drp + 4, at * tl.sum(dH1 * Ht0, axis=1))
                        tl.store(drp + 5, at * tl.sum(dH1 * Ht1, axis=1))
                        tl.store(drp + 6, at * tl.sum(dH1 * Ht2, axis=1))
                        tl.store(drp + 7, at * tl.sum(dH1 * Ht3, axis=1))
                        tl.store(drp + 8, at * tl.sum(dH2 * Ht0, axis=1))
                        tl.store(drp + 9, at * tl.sum(dH2 * Ht1, axis=1))
                        tl.store(drp + 10, at * tl.sum(dH2 * Ht2, axis=1))
                        tl.store(drp + 11, at * tl.sum(dH2 * Ht3, axis=1))
                        tl.store(drp + 12, at * tl.sum(dH3 * Ht0, axis=1))
                        tl.store(drp + 13, at * tl.sum(dH3 * Ht1, axis=1))
                        tl.store(drp + 14, at * tl.sum(dH3 * Ht2, axis=1))
                        tl.store(drp + 15, at * tl.sum(dH3 * Ht3, axis=1))

                        dHt0 = at * (r00 * dH0 + r10 * dH1 + r20 * dH2 + r30 * dH3)
                        dHt1 = at * (r01 * dH0 + r11 * dH1 + r21 * dH2 + r31 * dH3)
                        dHt2 = at * (r02 * dH0 + r12 * dH1 + r22 * dH2 + r32 * dH3)
                        dHt3 = at * (r03 * dH0 + r13 * dH1 + r23 * dH2 + r33 * dH3)

                        if USE_BETA:
                            zt = tl.sum(dHt0 * k0[:, None] + dHt1 * k1[:, None] + dHt2 * k2[:, None] + dHt3 * k3[:, None], axis=0)
                            dbt = -tl.sum(zt * ut, axis=0)
                            tl.store(DBETA_ptr + s_base + t, dbt)
                            dk0 = dk0 - bt * (tl.sum(dHt0 * ut[None, :], axis=1) + tl.sum(Hp0 * zt[None, :], axis=1))
                            dk1 = dk1 - bt * (tl.sum(dHt1 * ut[None, :], axis=1) + tl.sum(Hp1 * zt[None, :], axis=1))
                            dk2 = dk2 - bt * (tl.sum(dHt2 * ut[None, :], axis=1) + tl.sum(Hp2 * zt[None, :], axis=1))
                            dk3 = dk3 - bt * (tl.sum(dHt3 * ut[None, :], axis=1) + tl.sum(Hp3 * zt[None, :], axis=1))
                            bz = bt * zt[None, :]
                            dH0 = dHt0 - k0[:, None] * bz
                            dH1 = dHt1 - k1[:, None] * bz
                            dH2 = dHt2 - k2[:, None] * bz
                            dH3 = dHt3 - k3[:, None] * bz
                        else:
                            dH0 = dHt0
                            dH1 = dHt1
                            dH2 = dHt2
                            dH3 = dHt3

                        dkp = DK_ptr + qk_base + t * DK + offs_b * 4
                        tl.store(dkp + 0, dk0)
                        tl.store(dkp + 1, dk1)
                        tl.store(dkp + 2, dk2)
                        tl.store(dkp + 3, dk3)

                if HAS_DHPREV:
                    dp = DHPREV_ptr + ckpt_base + c * DK * DV
                    dH0 = dH0 + tl.load(dp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                    dH1 = dH1 + tl.load(dp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                    dH2 = dH2 + tl.load(dp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                    dH3 = dH3 + tl.load(dp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)
        else:
            for rev_c in range(N_CHUNKS):
                c = N_CHUNKS - 1 - rev_c
                t0 = c * CHUNK
                t1 = tl.minimum(T, t0 + CHUNK)
                clen = t1 - t0

                cp = HCKPT_ptr + ckpt_base + c * DK * DV
                Hc0 = tl.load(cp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                Hc1 = tl.load(cp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                Hc2 = tl.load(cp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                Hc3 = tl.load(cp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

                for lt in range(CHUNK):
                    if lt < clen:
                        t = t0 + lt
                        bp = HBUF_ptr + buf_base + lt * DK * DV
                        tl.store(bp + row0_off, Hc0, mask=bv_mask)
                        tl.store(bp + row1_off, Hc1, mask=bv_mask)
                        tl.store(bp + row2_off, Hc2, mask=bv_mask)
                        tl.store(bp + row3_off, Hc3, mask=bv_mask)

                        kp = K_ptr + qk_base + t * DK + offs_b * 4
                        k0 = tl.load(kp + 0).to(tl.float32)
                        k1 = tl.load(kp + 1).to(tl.float32)
                        k2 = tl.load(kp + 2).to(tl.float32)
                        k3 = tl.load(kp + 3).to(tl.float32)
                        vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                        at = tl.load(A_ptr + s_base + t).to(tl.float32)
                        gt = tl.load(G_ptr + s_base + t).to(tl.float32)

                        if USE_BETA:
                            bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                            u = tl.sum(Hc0 * k0[:, None] + Hc1 * k1[:, None] + Hc2 * k2[:, None] + Hc3 * k3[:, None], axis=0)
                            bu = bt * u[None, :]
                            Ht0 = Hc0 - k0[:, None] * bu
                            Ht1 = Hc1 - k1[:, None] * bu
                            Ht2 = Hc2 - k2[:, None] * bu
                            Ht3 = Hc3 - k3[:, None] * bu
                        else:
                            Ht0 = Hc0
                            Ht1 = Hc1
                            Ht2 = Hc2
                            Ht3 = Hc3

                        gv = gt * vt[None, :]
                        Hc0 = at * Ht0 + k0[:, None] * gv
                        Hc1 = at * Ht1 + k1[:, None] * gv
                        Hc2 = at * Ht2 + k2[:, None] * gv
                        Hc3 = at * Ht3 + k3[:, None] * gv

                for rev_lt in range(CHUNK):
                    lt = CHUNK - 1 - rev_lt
                    if lt < clen:
                        t = t0 + lt
                        bp = HBUF_ptr + buf_base + lt * DK * DV
                        Hp0 = tl.load(bp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                        Hp1 = tl.load(bp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                        Hp2 = tl.load(bp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                        Hp3 = tl.load(bp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

                        qp = Q_ptr + qk_base + t * DK + offs_b * 4
                        kp = K_ptr + qk_base + t * DK + offs_b * 4
                        q0 = tl.load(qp + 0).to(tl.float32)
                        q1 = tl.load(qp + 1).to(tl.float32)
                        q2 = tl.load(qp + 2).to(tl.float32)
                        q3 = tl.load(qp + 3).to(tl.float32)
                        k0 = tl.load(kp + 0).to(tl.float32)
                        k1 = tl.load(kp + 1).to(tl.float32)
                        k2 = tl.load(kp + 2).to(tl.float32)
                        k3 = tl.load(kp + 3).to(tl.float32)
                        vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                        at = tl.load(A_ptr + s_base + t).to(tl.float32)
                        gt = tl.load(G_ptr + s_base + t).to(tl.float32)
                        dyt = tl.load(DY_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)

                        if USE_BETA:
                            bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                            ut = tl.sum(Hp0 * k0[:, None] + Hp1 * k1[:, None] + Hp2 * k2[:, None] + Hp3 * k3[:, None], axis=0)
                            bu = bt * ut[None, :]
                            Ht0 = Hp0 - k0[:, None] * bu
                            Ht1 = Hp1 - k1[:, None] * bu
                            Ht2 = Hp2 - k2[:, None] * bu
                            Ht3 = Hp3 - k3[:, None] * bu
                        else:
                            bt = 0.0
                            ut = tl.zeros((DV_PAD,), dtype=tl.float32)
                            Ht0 = Hp0
                            Ht1 = Hp1
                            Ht2 = Hp2
                            Ht3 = Hp3

                        gv = gt * vt[None, :]
                        H0_t = at * Ht0 + k0[:, None] * gv
                        H1_t = at * Ht1 + k1[:, None] * gv
                        H2_t = at * Ht2 + k2[:, None] * gv
                        H3_t = at * Ht3 + k3[:, None] * gv

                        dqp = DQ_ptr + qk_base + t * DK + offs_b * 4
                        tl.store(dqp + 0, tl.sum(H0_t * dyt[None, :], axis=1))
                        tl.store(dqp + 1, tl.sum(H1_t * dyt[None, :], axis=1))
                        tl.store(dqp + 2, tl.sum(H2_t * dyt[None, :], axis=1))
                        tl.store(dqp + 3, tl.sum(H3_t * dyt[None, :], axis=1))

                        dH0 = dH0 + q0[:, None] * dyt[None, :]
                        dH1 = dH1 + q1[:, None] * dyt[None, :]
                        dH2 = dH2 + q2[:, None] * dyt[None, :]
                        dH3 = dH3 + q3[:, None] * dyt[None, :]

                        dHv0 = tl.sum(dH0 * vt[None, :], axis=1)
                        dHv1 = tl.sum(dH1 * vt[None, :], axis=1)
                        dHv2 = tl.sum(dH2 * vt[None, :], axis=1)
                        dHv3 = tl.sum(dH3 * vt[None, :], axis=1)
                        dHk = tl.sum(dH0 * k0[:, None] + dH1 * k1[:, None] + dH2 * k2[:, None] + dH3 * k3[:, None], axis=0)
                        dgt = tl.sum(k0 * dHv0 + k1 * dHv1 + k2 * dHv2 + k3 * dHv3, axis=0)
                        tl.store(DG_ptr + s_base + t, dgt)
                        tl.store(DV_ptr + v_base + t * DV + offs_v, gt * dHk, mask=v_mask)
                        dk0 = gt * dHv0
                        dk1 = gt * dHv1
                        dk2 = gt * dHv2
                        dk3 = gt * dHv3

                        dat = tl.sum(tl.sum(dH0 * Ht0 + dH1 * Ht1 + dH2 * Ht2 + dH3 * Ht3, axis=1), axis=0)
                        tl.store(DA_ptr + s_base + t, dat)

                        dHt0 = at * dH0
                        dHt1 = at * dH1
                        dHt2 = at * dH2
                        dHt3 = at * dH3

                        if USE_BETA:
                            zt = tl.sum(dHt0 * k0[:, None] + dHt1 * k1[:, None] + dHt2 * k2[:, None] + dHt3 * k3[:, None], axis=0)
                            dbt = -tl.sum(zt * ut, axis=0)
                            tl.store(DBETA_ptr + s_base + t, dbt)
                            dk0 = dk0 - bt * (tl.sum(dHt0 * ut[None, :], axis=1) + tl.sum(Hp0 * zt[None, :], axis=1))
                            dk1 = dk1 - bt * (tl.sum(dHt1 * ut[None, :], axis=1) + tl.sum(Hp1 * zt[None, :], axis=1))
                            dk2 = dk2 - bt * (tl.sum(dHt2 * ut[None, :], axis=1) + tl.sum(Hp2 * zt[None, :], axis=1))
                            dk3 = dk3 - bt * (tl.sum(dHt3 * ut[None, :], axis=1) + tl.sum(Hp3 * zt[None, :], axis=1))
                            bz = bt * zt[None, :]
                            dH0 = dHt0 - k0[:, None] * bz
                            dH1 = dHt1 - k1[:, None] * bz
                            dH2 = dHt2 - k2[:, None] * bz
                            dH3 = dHt3 - k3[:, None] * bz
                        else:
                            dH0 = dHt0
                            dH1 = dHt1
                            dH2 = dHt2
                            dH3 = dHt3

                        dkp = DK_ptr + qk_base + t * DK + offs_b * 4
                        tl.store(dkp + 0, dk0)
                        tl.store(dkp + 1, dk1)
                        tl.store(dkp + 2, dk2)
                        tl.store(dkp + 3, dk3)

                if HAS_DHPREV:
                    dp = DHPREV_ptr + ckpt_base + c * DK * DV
                    dH0 = dH0 + tl.load(dp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                    dH1 = dH1 + tl.load(dp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                    dH2 = dH2 + tl.load(dp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                    dH3 = dH3 + tl.load(dp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

        if HAS_INIT:
            dh0p = DH0_ptr + pid * DK * DV
            tl.store(dh0p + row0_off, dH0, mask=bv_mask)
            tl.store(dh0p + row1_off, dH1, mask=bv_mask)
            tl.store(dh0p + row2_off, dH2, mask=bv_mask)
            tl.store(dh0p + row3_off, dH3, mask=bv_mask)

    class _TritonHolonomyScanFn(torch.autograd.Function):
        """Single-Launch Fused Triton CUDA forward & exact O(T) reverse-adjoint backward (V3.5)."""

        @staticmethod
        def forward(ctx, q, k, v, alpha, beta, gamma, R, H_init, chunk_size: int):
            orig_dtype = v.dtype
            B, T, m, dk = q.shape
            dv = v.shape[-1]
            BM = B * m
            r = dk // 4
            C = chunk_size
            n_chunks = (T + C - 1) // C
            dv_pad = triton.next_power_of_2(max(16, dv))
            use_beta = beta is not None
            m_rot = R.shape[2] if R is not None else 0
            m_stat = m - m_rot
            has_init = H_init is not None

            qf = q.permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            kf = k.permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            vf = v.permute(0, 2, 1, 3).reshape(BM, T, dv).contiguous()
            af = alpha.permute(0, 2, 1).reshape(BM, T).contiguous()
            gf = gamma.permute(0, 2, 1).reshape(BM, T).contiguous()
            bf = beta.permute(0, 2, 1).reshape(BM, T).contiguous() if use_beta else af
            Rf = R.permute(0, 2, 1, 3, 4, 5).reshape(B * m_rot, T, r, 4, 4).contiguous() if m_rot > 0 else qf
            H0f = H_init.reshape(BM, dk, dv).contiguous() if has_init else qf

            Y = torch.empty(BM, T, dv, device=q.device, dtype=torch.float32)
            H_final = torch.empty(BM, dk, dv, device=q.device, dtype=torch.float32)
            H_ckpts = torch.empty(BM, n_chunks, dk, dv, device=q.device, dtype=torch.float32)

            with torch.cuda.device(q.device):
                if m_rot == 0:
                    _triton_norot_fwd_kernel[(BM,)](
                        qf, kf, vf, af, bf, gf, H0f, Y, H_final, H_ckpts,
                        T,
                        DK=dk, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                        USE_BETA=use_beta, HAS_INIT=has_init,
                    )
                elif m_stat == 0:
                    _triton_rot4_fwd_kernel[(BM,)](
                        qf, kf, vf, af, bf, gf, Rf, H0f, Y, H_final, H_ckpts,
                        T,
                        DK=dk, R_BLOCKS=r, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                        USE_BETA=use_beta, HAS_INIT=has_init,
                    )
                else:
                    # Single-Launch Fused Dual-Fiber: ALL B*m blocks execute simultaneously!
                    _triton_dualfiber_fwd_kernel[(BM,)](
                        qf, kf, vf, af, bf, gf, Rf, H0f, Y, H_final, H_ckpts,
                        T,
                        M_HEADS=m, M_STAT=m_stat, M_ROT=m_rot,
                        DK=dk, R_BLOCKS=r, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                        USE_BETA=use_beta, HAS_INIT=has_init,
                    )

            H_ckpts_save = H_ckpts.to(orig_dtype)
            ctx.save_for_backward(
                qf, kf, vf, af,
                bf if use_beta else q.new_empty(0),
                gf,
                Rf if m_rot > 0 else q.new_empty(0),
                H_ckpts_save,
            )
            ctx.meta = (B, T, m, m_stat, m_rot, dk, dv, dv_pad, C, n_chunks, use_beta, has_init, orig_dtype)

            Y_out = Y.reshape(B, m, T, dv).permute(0, 2, 1, 3).to(orig_dtype)
            H_final_out = H_final.reshape(B, m, dk, dv).to(orig_dtype)
            H_prev_out = H_ckpts_save.reshape(B, m, n_chunks, dk, dv).permute(0, 2, 1, 3, 4)
            return Y_out, H_final_out, H_prev_out

        @staticmethod
        def backward(ctx, dY_out, dH_final, dH_prev):
            qf, kf, vf, af, bf, gf, Rf, H_ckpts_s = ctx.saved_tensors
            B, T, m, m_stat, m_rot, dk, dv, dv_pad, C, n_chunks, use_beta, has_init, orig_dtype = ctx.meta
            BM = B * m
            r = dk // 4

            dYf = dY_out.permute(0, 2, 1, 3).reshape(BM, T, dv).contiguous()
            has_dhf = dH_final is not None
            has_dhp = dH_prev is not None
            dHFf = dH_final.reshape(BM, dk, dv).contiguous() if has_dhf else dYf
            dHPf = dH_prev.permute(0, 2, 1, 3, 4).reshape(BM, n_chunks, dk, dv).contiguous() if has_dhp else dYf

            dq = torch.empty(BM, T, dk, device=qf.device, dtype=torch.float32)
            dk_g = torch.empty(BM, T, dk, device=qf.device, dtype=torch.float32)
            dv_g = torch.empty(BM, T, dv, device=qf.device, dtype=torch.float32)
            da = torch.empty(BM, T, device=qf.device, dtype=torch.float32)
            dg = torch.empty(BM, T, device=qf.device, dtype=torch.float32)
            db = torch.empty(BM, T, device=qf.device, dtype=torch.float32) if use_beta else da
            dR = torch.empty(B * m_rot, T, r, 4, 4, device=qf.device, dtype=torch.float32) if m_rot > 0 else dq
            dH0 = torch.empty(BM, dk, dv, device=qf.device, dtype=torch.float32) if has_init else dq
            H_buf = torch.empty(BM, C, dk, dv, device=qf.device, dtype=torch.float32)

            with torch.cuda.device(qf.device):
                if m_rot == 0:
                    _triton_norot_bwd_kernel[(BM,)](
                        qf, kf, vf, af, bf if use_beta else af, gf,
                        H_ckpts_s.contiguous(), H_buf, dYf, dHFf, dHPf,
                        dq, dk_g, dv_g, da, db, dg, dH0,
                        T,
                        DK=dk, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                        USE_BETA=use_beta, HAS_INIT=has_init,
                        HAS_DHF=has_dhf, HAS_DHPREV=has_dhp,
                    )
                elif m_stat == 0:
                    _triton_rot4_bwd_kernel[(BM,)](
                        qf, kf, vf, af, bf if use_beta else af, gf, Rf,
                        H_ckpts_s.contiguous(), H_buf, dYf, dHFf, dHPf,
                        dq, dk_g, dv_g, da, db, dg, dR, dH0,
                        T,
                        DK=dk, R_BLOCKS=r, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                        USE_BETA=use_beta, HAS_INIT=has_init,
                        HAS_DHF=has_dhf, HAS_DHPREV=has_dhp,
                    )
                else:
                    _triton_dualfiber_bwd_kernel[(BM,)](
                        qf, kf, vf, af, bf if use_beta else af, gf, Rf,
                        H_ckpts_s.contiguous(), H_buf, dYf, dHFf, dHPf,
                        dq, dk_g, dv_g, da, db, dg, dR, dH0,
                        T,
                        M_HEADS=m, M_STAT=m_stat, M_ROT=m_rot,
                        DK=dk, R_BLOCKS=r, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                        USE_BETA=use_beta, HAS_INIT=has_init,
                        HAS_DHF=has_dhf, HAS_DHPREV=has_dhp,
                    )

            dq_out = dq.reshape(B, m, T, dk).permute(0, 2, 1, 3).to(orig_dtype)
            dk_out = dk_g.reshape(B, m, T, dk).permute(0, 2, 1, 3).to(orig_dtype)
            dv_out = dv_g.reshape(B, m, T, dv).permute(0, 2, 1, 3).to(orig_dtype)
            da_out = da.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype)
            db_out = db.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype) if use_beta else None
            dg_out = dg.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype)
            dR_out = dR.reshape(B, m_rot, T, r, 4, 4).permute(0, 2, 1, 3, 4, 5).to(orig_dtype) if m_rot > 0 else None
            dH0_out = dH0.reshape(B, m, dk, dv).to(orig_dtype) if has_init else None
            return dq_out, dk_out, dv_out, da_out, db_out, dg_out, dR_out, dH0_out, None


def _can_use_triton(tensor: torch.Tensor) -> bool:
    """Both historical opt-out flags apply to memory, prefix and closed-loop scans."""
    return (
        _HAS_TRITON
        and tensor.is_cuda
        and os.environ.get("HOLONOMY_NO_TRITON") != "1"
        and os.environ.get("HOLONOMY_DISABLE_TRITON") != "1"
    )


def is_triton_enabled(tensor: torch.Tensor, dk: int) -> bool:
    """Use fused Triton kernel on CUDA when Triton is installed and dk is a power-of-2 >= 4."""
    # V3.5 eliminates tl.dot completely -> supports dk = 4, 8, 16, 32!
    return _can_use_triton(tensor) and dk >= 4 and (dk & (dk - 1)) == 0


def flash_holonomy_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor | None,
    gamma: torch.Tensor,
    R: torch.Tensor | None,
    H_init: torch.Tensor | None = None,
    chunk_size: int = 32,
    force_pytorch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified V3.5 entry point with Single-Launch Fused Dual-Fiber Triton Dispatch!"""
    dk = q.shape[-1]
    if (not force_pytorch) and is_triton_enabled(q, dk):
        # Single kernel launch for ALL modes: No-Rot, Full-O(dk), AND Dual-Fiber (0 < m_rot < m)!
        return _TritonHolonomyScanFn.apply(q, k, v, alpha, beta, gamma, R, H_init, chunk_size)

    m = q.shape[2]
    if R is not None and R.shape[2] < m:
        m_rot = R.shape[2]
        m_stat = m - m_rot
        y_s, hf_s, hp_s = _FactoredHolonomyTorchFn.apply(
            q[:, :, :m_stat],
            k[:, :, :m_stat],
            v[:, :, :m_stat],
            alpha[:, :, :m_stat],
            beta[:, :, :m_stat] if beta is not None else None,
            gamma[:, :, :m_stat],
            None,
            H_init[:, :m_stat] if H_init is not None else None,
            chunk_size,
        )
        y_h, hf_h, hp_h = _FactoredHolonomyTorchFn.apply(
            q[:, :, m_stat:],
            k[:, :, m_stat:],
            v[:, :, m_stat:],
            alpha[:, :, m_stat:],
            beta[:, :, m_stat:] if beta is not None else None,
            gamma[:, :, m_stat:],
            R,
            H_init[:, m_stat:] if H_init is not None else None,
            chunk_size,
        )
        return (
            torch.cat([y_s, y_h], dim=2),
            torch.cat([hf_s, hf_h], dim=1),
            torch.cat([hp_s, hp_h], dim=2),
        )
    return _FactoredHolonomyTorchFn.apply(q, k, v, alpha, beta, gamma, R, H_init, chunk_size)


# ===========================================================================
# 3. V5 QUATERNION-DIRECT ZERO-MATRIX DUAL-FIBER KERNEL (2x less HBM, 0 R/dR!)
# ===========================================================================
# Applies Spin(4) = SU(2)_L x SU(2)_R directly to the 4 register rows of each
# 4x(d_v) block via p = L(qL) @ (R_bar(qR) @ t) WITHOUT ever constructing or
# storing the 4x4 SO(4) matrix R (or its backward gradient dR) in GPU HBM!
# ===========================================================================

def _quat_apply_rows_torch(
    qL: torch.Tensor, qR: torch.Tensor, Ht: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Spin(4) block action on (B, m_rot, r, 4, dv): returns (p = L(qL)@R_bar(qR)@Ht, m = R_bar(qR)@Ht)."""
    a, b, c, d = [x.unsqueeze(-1) for x in qL.unbind(-1)]
    p, q, r, s = [x.unsqueeze(-1) for x in qR.unbind(-1)]
    t0, t1, t2, t3 = Ht.unbind(-2)

    m0 = p * t0 + q * t1 + r * t2 + s * t3
    m1 = -q * t0 + p * t1 - s * t2 + r * t3
    m2 = -r * t0 + s * t1 + p * t2 - q * t3
    m3 = -s * t0 - r * t1 + q * t2 + p * t3

    p0 = a * m0 - b * m1 - c * m2 - d * m3
    p1 = b * m0 + a * m1 - d * m2 + c * m3
    p2 = c * m0 + d * m1 + a * m2 - b * m3
    p3 = d * m0 - c * m1 + b * m2 + a * m3
    return torch.stack([p0, p1, p2, p3], dim=-2), torch.stack([m0, m1, m2, m3], dim=-2)


def _quat_adjoint_rows_torch(
    qL: torch.Tensor, qR: torch.Tensor, Ht: torch.Tensor, m_mid: torch.Tensor, dp: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact reverse adjoint of _quat_apply_rows_torch -> (dHt, dqL, dqR)."""
    a, b, c, d = [x.unsqueeze(-1) for x in qL.unbind(-1)]
    p, q, r, s = [x.unsqueeze(-1) for x in qR.unbind(-1)]
    t0, t1, t2, t3 = Ht.unbind(-2)
    m0, m1, m2, m3 = m_mid.unbind(-2)
    dp0, dp1, dp2, dp3 = dp.unbind(-2)

    # dqL = dL / d(a, b, c, d)
    da = (dp0 * m0 + dp1 * m1 + dp2 * m2 + dp3 * m3).sum(dim=-1)
    db = (-dp0 * m1 + dp1 * m0 - dp2 * m3 + dp3 * m2).sum(dim=-1)
    dc = (-dp0 * m2 + dp1 * m3 + dp2 * m0 - dp3 * m1).sum(dim=-1)
    dd = (-dp0 * m3 - dp1 * m2 + dp2 * m1 + dp3 * m0).sum(dim=-1)
    dqL = torch.stack([da, db, dc, dd], dim=-1)

    # dm = L(qL)^T @ dp
    dm0 = a * dp0 + b * dp1 + c * dp2 + d * dp3
    dm1 = -b * dp0 + a * dp1 + d * dp2 - c * dp3
    dm2 = -c * dp0 - d * dp1 + a * dp2 + b * dp3
    dm3 = -d * dp0 + c * dp1 - b * dp2 + a * dp3

    # dqR = dL / d(p, q, r, s)
    dp_q = (dm0 * t0 + dm1 * t1 + dm2 * t2 + dm3 * t3).sum(dim=-1)
    dq_q = (dm0 * t1 - dm1 * t0 - dm2 * t3 + dm3 * t2).sum(dim=-1)
    dr_q = (dm0 * t2 + dm1 * t3 - dm2 * t0 - dm3 * t1).sum(dim=-1)
    ds_q = (dm0 * t3 - dm1 * t2 + dm2 * t1 - dm3 * t0).sum(dim=-1)
    dqR = torch.stack([dp_q, dq_q, dr_q, ds_q], dim=-1)

    # dHt = R_bar(qR)^T @ dm
    dHt0 = p * dm0 - q * dm1 - r * dm2 - s * dm3
    dHt1 = q * dm0 + p * dm1 + s * dm2 - r * dm3
    dHt2 = r * dm0 - s * dm1 + p * dm2 + q * dm3
    dHt3 = s * dm0 + r * dm1 - q * dm2 + p * dm3
    dHt = torch.stack([dHt0, dHt1, dHt2, dHt3], dim=-2)
    return dHt, dqL, dqR


class _FactoredHolonomyQuatTorchFn(torch.autograd.Function):
    """Exact PyTorch Quaternion-Direct Dual-Fiber forward & O(T) chunk-checkpointed adjoint (CPU/fallback)."""

    @staticmethod
    def forward(ctx, q, k, v, alpha, beta, gamma, qL, qR, H_init, chunk_size: int):
        B, T, m, dk = q.shape
        dv = v.shape[-1]
        r = dk // 4
        orig_dtype = v.dtype
        use_beta = beta is not None
        m_rot = qL.shape[2] if qL is not None else 0
        m_stat = m - m_rot
        has_init = H_init is not None

        qf, kf, vf = q.float(), k.float(), v.float()
        af, gf = alpha.float(), gamma.float()
        bf = beta.float() if use_beta else None
        qLf = qL.float() if m_rot > 0 else None
        qRf = qR.float() if m_rot > 0 else None

        H = (
            torch.zeros(B, m, dk, dv, device=q.device, dtype=torch.float32)
            if H_init is None
            else H_init.float().clone()
        )
        n_chunks = (T + chunk_size - 1) // chunk_size
        H_ckpts = torch.empty(B, n_chunks, m, dk, dv, device=q.device, dtype=torch.float32)
        Y = torch.empty(B, T, m, dv, device=q.device, dtype=torch.float32)

        for t in range(T):
            if (t % chunk_size) == 0:
                H_ckpts[:, t // chunk_size] = H
            kt, vt, qt = kf[:, t], vf[:, t], qf[:, t]
            at = af[:, t, :, None, None]
            gt = gf[:, t, :, None, None]
            if use_beta:
                bt = bf[:, t, :, None, None]
                ut = torch.einsum("bmk,bmkv->bmv", kt, H)
                Ht = H - bt * (kt.unsqueeze(-1) * ut.unsqueeze(-2))
            else:
                Ht = H

            if m_rot > 0:
                if m_stat > 0:
                    H_rot_s = at[:, :m_stat] * Ht[:, :m_stat]
                    p_h, _ = _quat_apply_rows_torch(
                        qLf[:, t], qRf[:, t], Ht[:, m_stat:].view(B, m_rot, r, 4, dv)
                    )
                    H_rot_h = at[:, m_stat:] * p_h.view(B, m_rot, dk, dv)
                    H_rot = torch.cat([H_rot_s, H_rot_h], dim=1)
                else:
                    p_h, _ = _quat_apply_rows_torch(qLf[:, t], qRf[:, t], Ht.view(B, m, r, 4, dv))
                    H_rot = at * p_h.view(B, m, dk, dv)
            else:
                H_rot = at * Ht

            H = H_rot + gt * (kt.unsqueeze(-1) * vt.unsqueeze(-2))
            Y[:, t] = torch.einsum("bmk,bmkv->bmv", qt, H)

        H_ckpts_s = H_ckpts.to(orig_dtype)
        ctx.save_for_backward(
            q, k, v, alpha,
            beta if use_beta else q.new_empty(0),
            gamma,
            qL if m_rot > 0 else q.new_empty(0),
            qR if m_rot > 0 else q.new_empty(0),
            H_ckpts_s,
        )
        ctx.meta = (chunk_size, use_beta, m_stat, m_rot, has_init, orig_dtype)
        return Y.to(orig_dtype), H.to(orig_dtype), H_ckpts_s

    @staticmethod
    def backward(ctx, dY_out, dH_final, dH_prev):
        q, k, v, alpha, beta, gamma, qL, qR, H_ckpts_s = ctx.saved_tensors
        chunk_size, use_beta, m_stat, m_rot, has_init, orig_dtype = ctx.meta
        B, T, m, dk = q.shape
        dv = v.shape[-1]
        r = dk // 4
        n_chunks = H_ckpts_s.shape[1]

        qf, kf, vf = q.float(), k.float(), v.float()
        af, gf = alpha.float(), gamma.float()
        bf = beta.float() if use_beta else None
        qLf = qL.float() if m_rot > 0 else None
        qRf = qR.float() if m_rot > 0 else None
        dYf = dY_out.float()

        dq = torch.empty_like(qf)
        dk_g = torch.empty_like(kf)
        dv_g = torch.empty_like(vf)
        da = torch.empty_like(af)
        dg = torch.empty_like(gf)
        db = torch.empty_like(af) if use_beta else None
        dqL = torch.empty_like(qLf) if m_rot > 0 else None
        dqR = torch.empty_like(qRf) if m_rot > 0 else None

        dH = (
            torch.zeros(B, m, dk, dv, device=q.device, dtype=torch.float32)
            if dH_final is None
            else dH_final.float().clone()
        )

        for c in range(n_chunks - 1, -1, -1):
            t0 = c * chunk_size
            t1 = min(T, t0 + chunk_size)
            clen = t1 - t0
            H_cur = H_ckpts_s[:, c].float()
            H_hist = [None] * clen
            for lt in range(clen):
                t = t0 + lt
                H_hist[lt] = H_cur
                kt, vt = kf[:, t], vf[:, t]
                at = af[:, t, :, None, None]
                gt = gf[:, t, :, None, None]
                if use_beta:
                    bt = bf[:, t, :, None, None]
                    ut = torch.einsum("bmk,bmkv->bmv", kt, H_cur)
                    Ht = H_cur - bt * (kt.unsqueeze(-1) * ut.unsqueeze(-2))
                else:
                    Ht = H_cur
                if m_rot > 0:
                    if m_stat > 0:
                        Hs = at[:, :m_stat] * Ht[:, :m_stat]
                        ph, _ = _quat_apply_rows_torch(qLf[:, t], qRf[:, t], Ht[:, m_stat:].view(B, m_rot, r, 4, dv))
                        H_rot = torch.cat([Hs, at[:, m_stat:] * ph.view(B, m_rot, dk, dv)], dim=1)
                    else:
                        ph, _ = _quat_apply_rows_torch(qLf[:, t], qRf[:, t], Ht.view(B, m, r, 4, dv))
                        H_rot = at * ph.view(B, m, dk, dv)
                else:
                    H_rot = at * Ht
                H_cur = H_rot + gt * (kt.unsqueeze(-1) * vt.unsqueeze(-2))

            for lt in range(clen - 1, -1, -1):
                t = t0 + lt
                Hp = H_hist[lt]
                kt, vt, qt, dyt = kf[:, t], vf[:, t], qf[:, t], dYf[:, t]
                at = af[:, t, :, None, None]
                gt = gf[:, t, :, None, None]

                if use_beta:
                    bt = bf[:, t, :, None, None]
                    ut = torch.einsum("bmk,bmkv->bmv", kt, Hp)
                    Ht = Hp - bt * (kt.unsqueeze(-1) * ut.unsqueeze(-2))
                else:
                    ut = None
                    Ht = Hp

                if m_rot > 0:
                    Ht_rot = Ht[:, m_stat:] if m_stat > 0 else Ht
                    p_h, m_mid = _quat_apply_rows_torch(qLf[:, t], qRf[:, t], Ht_rot.view(B, m_rot, r, 4, dv))
                    p_full = (
                        torch.cat([Ht[:, :m_stat], p_h.view(B, m_rot, dk, dv)], dim=1)
                        if m_stat > 0
                        else p_h.view(B, m, dk, dv)
                    )
                else:
                    m_mid = None
                    p_full = Ht

                H_t = at * p_full + gt * (kt.unsqueeze(-1) * vt.unsqueeze(-2))
                dq[:, t] = torch.einsum("bmkv,bmv->bmk", H_t, dyt)
                dH = dH + qt.unsqueeze(-1) * dyt.unsqueeze(-2)

                dHv = torch.einsum("bmkv,bmv->bmk", dH, vt)
                dHk = torch.einsum("bmkv,bmk->bmv", dH, kt)
                dg[:, t] = (kt * dHv).sum(dim=-1)
                dv_g[:, t] = gf[:, t].unsqueeze(-1) * dHk
                dk_t = gf[:, t].unsqueeze(-1) * dHv

                da[:, t] = (dH * p_full).sum(dim=(-1, -2))
                dp_full = at * dH

                if m_rot > 0:
                    dp_rot = (dp_full[:, m_stat:] if m_stat > 0 else dp_full).view(B, m_rot, r, 4, dv)
                    Ht_rot_v = (Ht[:, m_stat:] if m_stat > 0 else Ht).view(B, m_rot, r, 4, dv)
                    dHt_rot, dqL_t, dqR_t = _quat_adjoint_rows_torch(qLf[:, t], qRf[:, t], Ht_rot_v, m_mid, dp_rot)
                    dqL[:, t] = dqL_t
                    dqR[:, t] = dqR_t
                    dHt = (
                        torch.cat([dp_full[:, :m_stat], dHt_rot.view(B, m_rot, dk, dv)], dim=1)
                        if m_stat > 0
                        else dHt_rot.view(B, m, dk, dv)
                    )
                else:
                    dHt = dp_full

                if use_beta:
                    zt = torch.einsum("bmkv,bmk->bmv", dHt, kt)
                    db[:, t] = -(zt * ut).sum(dim=-1)
                    dk_t = dk_t - bf[:, t].unsqueeze(-1) * (
                        torch.einsum("bmkv,bmv->bmk", dHt, ut) + torch.einsum("bmkv,bmv->bmk", Hp, zt)
                    )
                    dH = dHt - bf[:, t, :, None, None] * (kt.unsqueeze(-1) * zt.unsqueeze(-2))
                else:
                    dH = dHt
                dk_g[:, t] = dk_t

            if dH_prev is not None:
                dH = dH + dH_prev[:, c].float()

        return (
            dq.to(orig_dtype),
            dk_g.to(orig_dtype),
            dv_g.to(orig_dtype),
            da.to(orig_dtype),
            db.to(orig_dtype) if use_beta else None,
            dg.to(orig_dtype),
            dqL.to(orig_dtype) if m_rot > 0 else None,
            dqR.to(orig_dtype) if m_rot > 0 else None,
            dH.to(orig_dtype) if has_init else None,
            None,
        )


if _HAS_TRITON:

    @triton.jit
    def _triton_dualfiber_quat_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, BETA_ptr, G_ptr, QL_ptr, QR_ptr,
        H0_ptr, Y_ptr, HF_ptr, HCKPT_ptr,
        T,
        M_HEADS: tl.constexpr,
        M_STAT: tl.constexpr,
        M_ROT: tl.constexpr,
        DK: tl.constexpr,
        R_BLOCKS: tl.constexpr,
        DV: tl.constexpr,
        DV_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        USE_BETA: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        """V5 Quaternion-Direct Single-Launch Dual-Fiber Forward Kernel:
        Loads 8 quaternion floats (qL, qR) instead of 16 matrix floats (2x less HBM traffic, ZERO R tensor!).
        Supports BOTH Dual-Fiber (0 < M_STAT < M_HEADS) AND Full-O(dk) (M_STAT == 0)!
        """
        pid = tl.program_id(0)
        b_idx = pid // M_HEADS
        h_idx = pid % M_HEADS
        is_rot = h_idx >= M_STAT
        r_pid = b_idx * M_ROT + tl.maximum(0, h_idx - M_STAT)

        offs_b = tl.arange(0, R_BLOCKS)
        offs_v = tl.arange(0, DV_PAD)
        v_mask = offs_v < DV
        bv_mask = v_mask[None, :]

        row0_off = (offs_b[:, None] * 4 + 0) * DV + offs_v[None, :]
        row1_off = (offs_b[:, None] * 4 + 1) * DV + offs_v[None, :]
        row2_off = (offs_b[:, None] * 4 + 2) * DV + offs_v[None, :]
        row3_off = (offs_b[:, None] * 4 + 3) * DV + offs_v[None, :]

        if HAS_INIT:
            hb = H0_ptr + pid * DK * DV
            H0 = tl.load(hb + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
            H1 = tl.load(hb + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
            H2 = tl.load(hb + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
            H3 = tl.load(hb + row3_off, mask=bv_mask, other=0.0).to(tl.float32)
        else:
            H0 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            H1 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            H2 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            H3 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)

        qk_base = pid * T * DK
        v_base = pid * T * DV
        s_base = pid * T
        q_base = r_pid * T * R_BLOCKS * 4
        ckpt_base = pid * N_CHUNKS * DK * DV

        if is_rot:
            for t in range(T):
                if (t % CHUNK) == 0:
                    c_idx = t // CHUNK
                    cp = HCKPT_ptr + ckpt_base + c_idx * DK * DV
                    tl.store(cp + row0_off, H0, mask=bv_mask)
                    tl.store(cp + row1_off, H1, mask=bv_mask)
                    tl.store(cp + row2_off, H2, mask=bv_mask)
                    tl.store(cp + row3_off, H3, mask=bv_mask)

                qp = Q_ptr + qk_base + t * DK + offs_b * 4
                kp = K_ptr + qk_base + t * DK + offs_b * 4
                q0 = tl.load(qp + 0).to(tl.float32)
                q1 = tl.load(qp + 1).to(tl.float32)
                q2 = tl.load(qp + 2).to(tl.float32)
                q3 = tl.load(qp + 3).to(tl.float32)
                k0 = tl.load(kp + 0).to(tl.float32)
                k1 = tl.load(kp + 1).to(tl.float32)
                k2 = tl.load(kp + 2).to(tl.float32)
                k3 = tl.load(kp + 3).to(tl.float32)
                vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                at = tl.load(A_ptr + s_base + t).to(tl.float32)
                gt = tl.load(G_ptr + s_base + t).to(tl.float32)

                if USE_BETA:
                    bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                    u = tl.sum(H0 * k0[:, None] + H1 * k1[:, None] + H2 * k2[:, None] + H3 * k3[:, None], axis=0)
                    bu = bt * u[None, :]
                    t0 = H0 - k0[:, None] * bu
                    t1 = H1 - k1[:, None] * bu
                    t2 = H2 - k2[:, None] * bu
                    t3 = H3 - k3[:, None] * bu
                else:
                    t0 = H0
                    t1 = H1
                    t2 = H2
                    t3 = H3

                # Load ONLY 8 quaternion floats (qL = (a,b,c,d), qR = (p,q,r,s))!
                qlp = QL_ptr + q_base + t * R_BLOCKS * 4 + offs_b * 4
                qrp = QR_ptr + q_base + t * R_BLOCKS * 4 + offs_b * 4
                qa = tl.load(qlp + 0).to(tl.float32)[:, None]
                qb = tl.load(qlp + 1).to(tl.float32)[:, None]
                qc = tl.load(qlp + 2).to(tl.float32)[:, None]
                qd = tl.load(qlp + 3).to(tl.float32)[:, None]
                qp_r = tl.load(qrp + 0).to(tl.float32)[:, None]
                qq_r = tl.load(qrp + 1).to(tl.float32)[:, None]
                qr_r = tl.load(qrp + 2).to(tl.float32)[:, None]
                qs_r = tl.load(qrp + 3).to(tl.float32)[:, None]

                # Step 1: m = R_bar(qR) @ t
                m0 = qp_r * t0 + qq_r * t1 + qr_r * t2 + qs_r * t3
                m1 = -qq_r * t0 + qp_r * t1 - qs_r * t2 + qr_r * t3
                m2 = -qr_r * t0 + qs_r * t1 + qp_r * t2 - qq_r * t3
                m3 = -qs_r * t0 - qr_r * t1 + qq_r * t2 + qp_r * t3

                # Step 2: p = L(qL) @ m
                p0 = qa * m0 - qb * m1 - qc * m2 - qd * m3
                p1 = qb * m0 + qa * m1 - qd * m2 + qc * m3
                p2 = qc * m0 + qd * m1 + qa * m2 - qb * m3
                p3 = qd * m0 - qc * m1 + qb * m2 + qa * m3

                gv = gt * vt[None, :]
                H0 = at * p0 + k0[:, None] * gv
                H1 = at * p1 + k1[:, None] * gv
                H2 = at * p2 + k2[:, None] * gv
                H3 = at * p3 + k3[:, None] * gv

                yt = tl.sum(H0 * q0[:, None] + H1 * q1[:, None] + H2 * q2[:, None] + H3 * q3[:, None], axis=0)
                tl.store(Y_ptr + v_base + t * DV + offs_v, yt, mask=v_mask)
        else:
            for t in range(T):
                if (t % CHUNK) == 0:
                    c_idx = t // CHUNK
                    cp = HCKPT_ptr + ckpt_base + c_idx * DK * DV
                    tl.store(cp + row0_off, H0, mask=bv_mask)
                    tl.store(cp + row1_off, H1, mask=bv_mask)
                    tl.store(cp + row2_off, H2, mask=bv_mask)
                    tl.store(cp + row3_off, H3, mask=bv_mask)

                qp = Q_ptr + qk_base + t * DK + offs_b * 4
                kp = K_ptr + qk_base + t * DK + offs_b * 4
                q0 = tl.load(qp + 0).to(tl.float32)
                q1 = tl.load(qp + 1).to(tl.float32)
                q2 = tl.load(qp + 2).to(tl.float32)
                q3 = tl.load(qp + 3).to(tl.float32)
                k0 = tl.load(kp + 0).to(tl.float32)
                k1 = tl.load(kp + 1).to(tl.float32)
                k2 = tl.load(kp + 2).to(tl.float32)
                k3 = tl.load(kp + 3).to(tl.float32)
                vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                at = tl.load(A_ptr + s_base + t).to(tl.float32)
                gt = tl.load(G_ptr + s_base + t).to(tl.float32)

                if USE_BETA:
                    bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                    u = tl.sum(H0 * k0[:, None] + H1 * k1[:, None] + H2 * k2[:, None] + H3 * k3[:, None], axis=0)
                    bu = bt * u[None, :]
                    t0 = H0 - k0[:, None] * bu
                    t1 = H1 - k1[:, None] * bu
                    t2 = H2 - k2[:, None] * bu
                    t3 = H3 - k3[:, None] * bu
                else:
                    t0 = H0
                    t1 = H1
                    t2 = H2
                    t3 = H3

                gv = gt * vt[None, :]
                H0 = at * t0 + k0[:, None] * gv
                H1 = at * t1 + k1[:, None] * gv
                H2 = at * t2 + k2[:, None] * gv
                H3 = at * t3 + k3[:, None] * gv

                yt = tl.sum(H0 * q0[:, None] + H1 * q1[:, None] + H2 * q2[:, None] + H3 * q3[:, None], axis=0)
                tl.store(Y_ptr + v_base + t * DV + offs_v, yt, mask=v_mask)

        hf = HF_ptr + pid * DK * DV
        tl.store(hf + row0_off, H0, mask=bv_mask)
        tl.store(hf + row1_off, H1, mask=bv_mask)
        tl.store(hf + row2_off, H2, mask=bv_mask)
        tl.store(hf + row3_off, H3, mask=bv_mask)

    @triton.jit
    def _triton_dualfiber_quat_bwd_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, BETA_ptr, G_ptr, QL_ptr, QR_ptr,
        HCKPT_ptr, HBUF_ptr, DY_ptr, DHF_ptr, DHPREV_ptr,
        DQ_ptr, DK_ptr, DV_ptr, DA_ptr, DBETA_ptr, DG_ptr, DQL_ptr, DQR_ptr, DH0_ptr,
        T,
        M_HEADS: tl.constexpr,
        M_STAT: tl.constexpr,
        M_ROT: tl.constexpr,
        DK: tl.constexpr,
        R_BLOCKS: tl.constexpr,
        DV: tl.constexpr,
        DV_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        USE_BETA: tl.constexpr,
        HAS_INIT: tl.constexpr,
        HAS_DHF: tl.constexpr,
        HAS_DHPREV: tl.constexpr,
    ):
        """V5 Quaternion-Direct Single-Launch Dual-Fiber Exact O(T) Reverse-Adjoint Backward Kernel!"""
        pid = tl.program_id(0)
        b_idx = pid // M_HEADS
        h_idx = pid % M_HEADS
        is_rot = h_idx >= M_STAT
        r_pid = b_idx * M_ROT + tl.maximum(0, h_idx - M_STAT)

        offs_b = tl.arange(0, R_BLOCKS)
        offs_v = tl.arange(0, DV_PAD)
        v_mask = offs_v < DV
        bv_mask = v_mask[None, :]

        row0_off = (offs_b[:, None] * 4 + 0) * DV + offs_v[None, :]
        row1_off = (offs_b[:, None] * 4 + 1) * DV + offs_v[None, :]
        row2_off = (offs_b[:, None] * 4 + 2) * DV + offs_v[None, :]
        row3_off = (offs_b[:, None] * 4 + 3) * DV + offs_v[None, :]

        qk_base = pid * T * DK
        v_base = pid * T * DV
        s_base = pid * T
        q_base = r_pid * T * R_BLOCKS * 4
        ckpt_base = pid * N_CHUNKS * DK * DV
        buf_base = pid * CHUNK * DK * DV

        if HAS_DHF:
            dhp = DHF_ptr + pid * DK * DV
            dH0 = tl.load(dhp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
            dH1 = tl.load(dhp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
            dH2 = tl.load(dhp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
            dH3 = tl.load(dhp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)
        else:
            dH0 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            dH1 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            dH2 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)
            dH3 = tl.zeros((R_BLOCKS, DV_PAD), dtype=tl.float32)

        if is_rot:
            for rev_c in range(N_CHUNKS):
                c = N_CHUNKS - 1 - rev_c
                t0 = c * CHUNK
                t1 = tl.minimum(T, t0 + CHUNK)
                clen = t1 - t0

                cp = HCKPT_ptr + ckpt_base + c * DK * DV
                Hc0 = tl.load(cp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                Hc1 = tl.load(cp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                Hc2 = tl.load(cp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                Hc3 = tl.load(cp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

                for lt in range(CHUNK):
                    if lt < clen:
                        t = t0 + lt
                        bp = HBUF_ptr + buf_base + lt * DK * DV
                        tl.store(bp + row0_off, Hc0, mask=bv_mask)
                        tl.store(bp + row1_off, Hc1, mask=bv_mask)
                        tl.store(bp + row2_off, Hc2, mask=bv_mask)
                        tl.store(bp + row3_off, Hc3, mask=bv_mask)

                        kp = K_ptr + qk_base + t * DK + offs_b * 4
                        k0 = tl.load(kp + 0).to(tl.float32)
                        k1 = tl.load(kp + 1).to(tl.float32)
                        k2 = tl.load(kp + 2).to(tl.float32)
                        k3 = tl.load(kp + 3).to(tl.float32)
                        vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                        at = tl.load(A_ptr + s_base + t).to(tl.float32)
                        gt = tl.load(G_ptr + s_base + t).to(tl.float32)

                        if USE_BETA:
                            bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                            u = tl.sum(Hc0 * k0[:, None] + Hc1 * k1[:, None] + Hc2 * k2[:, None] + Hc3 * k3[:, None], axis=0)
                            bu = bt * u[None, :]
                            Ht0 = Hc0 - k0[:, None] * bu
                            Ht1 = Hc1 - k1[:, None] * bu
                            Ht2 = Hc2 - k2[:, None] * bu
                            Ht3 = Hc3 - k3[:, None] * bu
                        else:
                            Ht0 = Hc0
                            Ht1 = Hc1
                            Ht2 = Hc2
                            Ht3 = Hc3

                        qlp = QL_ptr + q_base + t * R_BLOCKS * 4 + offs_b * 4
                        qrp = QR_ptr + q_base + t * R_BLOCKS * 4 + offs_b * 4
                        qa = tl.load(qlp + 0).to(tl.float32)[:, None]
                        qb = tl.load(qlp + 1).to(tl.float32)[:, None]
                        qc = tl.load(qlp + 2).to(tl.float32)[:, None]
                        qd = tl.load(qlp + 3).to(tl.float32)[:, None]
                        qp_r = tl.load(qrp + 0).to(tl.float32)[:, None]
                        qq_r = tl.load(qrp + 1).to(tl.float32)[:, None]
                        qr_r = tl.load(qrp + 2).to(tl.float32)[:, None]
                        qs_r = tl.load(qrp + 3).to(tl.float32)[:, None]

                        m0 = qp_r * Ht0 + qq_r * Ht1 + qr_r * Ht2 + qs_r * Ht3
                        m1 = -qq_r * Ht0 + qp_r * Ht1 - qs_r * Ht2 + qr_r * Ht3
                        m2 = -qr_r * Ht0 + qs_r * Ht1 + qp_r * Ht2 - qq_r * Ht3
                        m3 = -qs_r * Ht0 - qr_r * Ht1 + qq_r * Ht2 + qp_r * Ht3

                        p0 = qa * m0 - qb * m1 - qc * m2 - qd * m3
                        p1 = qb * m0 + qa * m1 - qd * m2 + qc * m3
                        p2 = qc * m0 + qd * m1 + qa * m2 - qb * m3
                        p3 = qd * m0 - qc * m1 + qb * m2 + qa * m3

                        gv = gt * vt[None, :]
                        Hc0 = at * p0 + k0[:, None] * gv
                        Hc1 = at * p1 + k1[:, None] * gv
                        Hc2 = at * p2 + k2[:, None] * gv
                        Hc3 = at * p3 + k3[:, None] * gv

                for rev_lt in range(CHUNK):
                    lt = CHUNK - 1 - rev_lt
                    if lt < clen:
                        t = t0 + lt
                        bp = HBUF_ptr + buf_base + lt * DK * DV
                        Hp0 = tl.load(bp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                        Hp1 = tl.load(bp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                        Hp2 = tl.load(bp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                        Hp3 = tl.load(bp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

                        qp = Q_ptr + qk_base + t * DK + offs_b * 4
                        kp = K_ptr + qk_base + t * DK + offs_b * 4
                        q0 = tl.load(qp + 0).to(tl.float32)
                        q1 = tl.load(qp + 1).to(tl.float32)
                        q2 = tl.load(qp + 2).to(tl.float32)
                        q3 = tl.load(qp + 3).to(tl.float32)
                        k0 = tl.load(kp + 0).to(tl.float32)
                        k1 = tl.load(kp + 1).to(tl.float32)
                        k2 = tl.load(kp + 2).to(tl.float32)
                        k3 = tl.load(kp + 3).to(tl.float32)
                        vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                        at = tl.load(A_ptr + s_base + t).to(tl.float32)
                        gt = tl.load(G_ptr + s_base + t).to(tl.float32)
                        dyt = tl.load(DY_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)

                        if USE_BETA:
                            bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                            ut = tl.sum(Hp0 * k0[:, None] + Hp1 * k1[:, None] + Hp2 * k2[:, None] + Hp3 * k3[:, None], axis=0)
                            bu = bt * ut[None, :]
                            Ht0 = Hp0 - k0[:, None] * bu
                            Ht1 = Hp1 - k1[:, None] * bu
                            Ht2 = Hp2 - k2[:, None] * bu
                            Ht3 = Hp3 - k3[:, None] * bu
                        else:
                            bt = 0.0
                            ut = tl.zeros((DV_PAD,), dtype=tl.float32)
                            Ht0 = Hp0
                            Ht1 = Hp1
                            Ht2 = Hp2
                            Ht3 = Hp3

                        qlp = QL_ptr + q_base + t * R_BLOCKS * 4 + offs_b * 4
                        qrp = QR_ptr + q_base + t * R_BLOCKS * 4 + offs_b * 4
                        qa = tl.load(qlp + 0).to(tl.float32)[:, None]
                        qb = tl.load(qlp + 1).to(tl.float32)[:, None]
                        qc = tl.load(qlp + 2).to(tl.float32)[:, None]
                        qd = tl.load(qlp + 3).to(tl.float32)[:, None]
                        qp_r = tl.load(qrp + 0).to(tl.float32)[:, None]
                        qq_r = tl.load(qrp + 1).to(tl.float32)[:, None]
                        qr_r = tl.load(qrp + 2).to(tl.float32)[:, None]
                        qs_r = tl.load(qrp + 3).to(tl.float32)[:, None]

                        m0 = qp_r * Ht0 + qq_r * Ht1 + qr_r * Ht2 + qs_r * Ht3
                        m1 = -qq_r * Ht0 + qp_r * Ht1 - qs_r * Ht2 + qr_r * Ht3
                        m2 = -qr_r * Ht0 + qs_r * Ht1 + qp_r * Ht2 - qq_r * Ht3
                        m3 = -qs_r * Ht0 - qr_r * Ht1 + qq_r * Ht2 + qp_r * Ht3

                        p0 = qa * m0 - qb * m1 - qc * m2 - qd * m3
                        p1 = qb * m0 + qa * m1 - qd * m2 + qc * m3
                        p2 = qc * m0 + qd * m1 + qa * m2 - qb * m3
                        p3 = qd * m0 - qc * m1 + qb * m2 + qa * m3

                        gv = gt * vt[None, :]
                        H0_t = at * p0 + k0[:, None] * gv
                        H1_t = at * p1 + k1[:, None] * gv
                        H2_t = at * p2 + k2[:, None] * gv
                        H3_t = at * p3 + k3[:, None] * gv

                        dqp = DQ_ptr + qk_base + t * DK + offs_b * 4
                        tl.store(dqp + 0, tl.sum(H0_t * dyt[None, :], axis=1))
                        tl.store(dqp + 1, tl.sum(H1_t * dyt[None, :], axis=1))
                        tl.store(dqp + 2, tl.sum(H2_t * dyt[None, :], axis=1))
                        tl.store(dqp + 3, tl.sum(H3_t * dyt[None, :], axis=1))

                        dH0 = dH0 + q0[:, None] * dyt[None, :]
                        dH1 = dH1 + q1[:, None] * dyt[None, :]
                        dH2 = dH2 + q2[:, None] * dyt[None, :]
                        dH3 = dH3 + q3[:, None] * dyt[None, :]

                        dHv0 = tl.sum(dH0 * vt[None, :], axis=1)
                        dHv1 = tl.sum(dH1 * vt[None, :], axis=1)
                        dHv2 = tl.sum(dH2 * vt[None, :], axis=1)
                        dHv3 = tl.sum(dH3 * vt[None, :], axis=1)
                        dHk = tl.sum(dH0 * k0[:, None] + dH1 * k1[:, None] + dH2 * k2[:, None] + dH3 * k3[:, None], axis=0)
                        dgt = tl.sum(k0 * dHv0 + k1 * dHv1 + k2 * dHv2 + k3 * dHv3, axis=0)
                        tl.store(DG_ptr + s_base + t, dgt)
                        tl.store(DV_ptr + v_base + t * DV + offs_v, gt * dHk, mask=v_mask)
                        dk0 = gt * dHv0
                        dk1 = gt * dHv1
                        dk2 = gt * dHv2
                        dk3 = gt * dHv3

                        dat = tl.sum(tl.sum(dH0 * p0 + dH1 * p1 + dH2 * p2 + dH3 * p3, axis=1), axis=0)
                        tl.store(DA_ptr + s_base + t, dat)

                        dp0 = at * dH0
                        dp1 = at * dH1
                        dp2 = at * dH2
                        dp3 = at * dH3

                        # Exact dqL (ONLY 4 sums instead of 16 dR reductions -> 2x faster backward!)
                        dqlp = DQL_ptr + q_base + t * R_BLOCKS * 4 + offs_b * 4
                        tl.store(dqlp + 0, tl.sum(dp0 * m0 + dp1 * m1 + dp2 * m2 + dp3 * m3, axis=1))
                        tl.store(dqlp + 1, tl.sum(-dp0 * m1 + dp1 * m0 - dp2 * m3 + dp3 * m2, axis=1))
                        tl.store(dqlp + 2, tl.sum(-dp0 * m2 + dp1 * m3 + dp2 * m0 - dp3 * m1, axis=1))
                        tl.store(dqlp + 3, tl.sum(-dp0 * m3 - dp1 * m2 + dp2 * m1 + dp3 * m0, axis=1))

                        # dm = L(qL)^T @ dp
                        dm0 = qa * dp0 + qb * dp1 + qc * dp2 + qd * dp3
                        dm1 = -qb * dp0 + qa * dp1 + qd * dp2 - qc * dp3
                        dm2 = -qc * dp0 - qd * dp1 + qa * dp2 + qb * dp3
                        dm3 = -qd * dp0 + qc * dp1 - qb * dp2 + qa * dp3

                        # Exact dqR (4 sums!)
                        dqrp = DQR_ptr + q_base + t * R_BLOCKS * 4 + offs_b * 4
                        tl.store(dqrp + 0, tl.sum(dm0 * Ht0 + dm1 * Ht1 + dm2 * Ht2 + dm3 * Ht3, axis=1))
                        tl.store(dqrp + 1, tl.sum(dm0 * Ht1 - dm1 * Ht0 - dm2 * Ht3 + dm3 * Ht2, axis=1))
                        tl.store(dqrp + 2, tl.sum(dm0 * Ht2 + dm1 * Ht3 - dm2 * Ht0 - dm3 * Ht1, axis=1))
                        tl.store(dqrp + 3, tl.sum(dm0 * Ht3 - dm1 * Ht2 + dm2 * Ht1 - dm3 * Ht0, axis=1))

                        # dHt = R_bar(qR)^T @ dm
                        dHt0 = qp_r * dm0 - qq_r * dm1 - qr_r * dm2 - qs_r * dm3
                        dHt1 = qq_r * dm0 + qp_r * dm1 + qs_r * dm2 - qr_r * dm3
                        dHt2 = qr_r * dm0 - qs_r * dm1 + qp_r * dm2 + qq_r * dm3
                        dHt3 = qs_r * dm0 + qr_r * dm1 - qq_r * dm2 + qp_r * dm3

                        if USE_BETA:
                            zt = tl.sum(dHt0 * k0[:, None] + dHt1 * k1[:, None] + dHt2 * k2[:, None] + dHt3 * k3[:, None], axis=0)
                            dbt = -tl.sum(zt * ut, axis=0)
                            tl.store(DBETA_ptr + s_base + t, dbt)
                            dk0 = dk0 - bt * (tl.sum(dHt0 * ut[None, :], axis=1) + tl.sum(Hp0 * zt[None, :], axis=1))
                            dk1 = dk1 - bt * (tl.sum(dHt1 * ut[None, :], axis=1) + tl.sum(Hp1 * zt[None, :], axis=1))
                            dk2 = dk2 - bt * (tl.sum(dHt2 * ut[None, :], axis=1) + tl.sum(Hp2 * zt[None, :], axis=1))
                            dk3 = dk3 - bt * (tl.sum(dHt3 * ut[None, :], axis=1) + tl.sum(Hp3 * zt[None, :], axis=1))
                            bz = bt * zt[None, :]
                            dH0 = dHt0 - k0[:, None] * bz
                            dH1 = dHt1 - k1[:, None] * bz
                            dH2 = dHt2 - k2[:, None] * bz
                            dH3 = dHt3 - k3[:, None] * bz
                        else:
                            dH0 = dHt0
                            dH1 = dHt1
                            dH2 = dHt2
                            dH3 = dHt3

                        dkp = DK_ptr + qk_base + t * DK + offs_b * 4
                        tl.store(dkp + 0, dk0)
                        tl.store(dkp + 1, dk1)
                        tl.store(dkp + 2, dk2)
                        tl.store(dkp + 3, dk3)

                if HAS_DHPREV:
                    dp = DHPREV_ptr + ckpt_base + c * DK * DV
                    dH0 = dH0 + tl.load(dp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                    dH1 = dH1 + tl.load(dp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                    dH2 = dH2 + tl.load(dp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                    dH3 = dH3 + tl.load(dp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)
        else:
            for rev_c in range(N_CHUNKS):
                c = N_CHUNKS - 1 - rev_c
                t0 = c * CHUNK
                t1 = tl.minimum(T, t0 + CHUNK)
                clen = t1 - t0

                cp = HCKPT_ptr + ckpt_base + c * DK * DV
                Hc0 = tl.load(cp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                Hc1 = tl.load(cp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                Hc2 = tl.load(cp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                Hc3 = tl.load(cp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

                for lt in range(CHUNK):
                    if lt < clen:
                        t = t0 + lt
                        bp = HBUF_ptr + buf_base + lt * DK * DV
                        tl.store(bp + row0_off, Hc0, mask=bv_mask)
                        tl.store(bp + row1_off, Hc1, mask=bv_mask)
                        tl.store(bp + row2_off, Hc2, mask=bv_mask)
                        tl.store(bp + row3_off, Hc3, mask=bv_mask)

                        kp = K_ptr + qk_base + t * DK + offs_b * 4
                        k0 = tl.load(kp + 0).to(tl.float32)
                        k1 = tl.load(kp + 1).to(tl.float32)
                        k2 = tl.load(kp + 2).to(tl.float32)
                        k3 = tl.load(kp + 3).to(tl.float32)
                        vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                        at = tl.load(A_ptr + s_base + t).to(tl.float32)
                        gt = tl.load(G_ptr + s_base + t).to(tl.float32)

                        if USE_BETA:
                            bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                            u = tl.sum(Hc0 * k0[:, None] + Hc1 * k1[:, None] + Hc2 * k2[:, None] + Hc3 * k3[:, None], axis=0)
                            bu = bt * u[None, :]
                            Ht0 = Hc0 - k0[:, None] * bu
                            Ht1 = Hc1 - k1[:, None] * bu
                            Ht2 = Hc2 - k2[:, None] * bu
                            Ht3 = Hc3 - k3[:, None] * bu
                        else:
                            Ht0 = Hc0
                            Ht1 = Hc1
                            Ht2 = Hc2
                            Ht3 = Hc3

                        gv = gt * vt[None, :]
                        Hc0 = at * Ht0 + k0[:, None] * gv
                        Hc1 = at * Ht1 + k1[:, None] * gv
                        Hc2 = at * Ht2 + k2[:, None] * gv
                        Hc3 = at * Ht3 + k3[:, None] * gv

                for rev_lt in range(CHUNK):
                    lt = CHUNK - 1 - rev_lt
                    if lt < clen:
                        t = t0 + lt
                        bp = HBUF_ptr + buf_base + lt * DK * DV
                        Hp0 = tl.load(bp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                        Hp1 = tl.load(bp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                        Hp2 = tl.load(bp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                        Hp3 = tl.load(bp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

                        qp = Q_ptr + qk_base + t * DK + offs_b * 4
                        kp = K_ptr + qk_base + t * DK + offs_b * 4
                        q0 = tl.load(qp + 0).to(tl.float32)
                        q1 = tl.load(qp + 1).to(tl.float32)
                        q2 = tl.load(qp + 2).to(tl.float32)
                        q3 = tl.load(qp + 3).to(tl.float32)
                        k0 = tl.load(kp + 0).to(tl.float32)
                        k1 = tl.load(kp + 1).to(tl.float32)
                        k2 = tl.load(kp + 2).to(tl.float32)
                        k3 = tl.load(kp + 3).to(tl.float32)
                        vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                        at = tl.load(A_ptr + s_base + t).to(tl.float32)
                        gt = tl.load(G_ptr + s_base + t).to(tl.float32)
                        dyt = tl.load(DY_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)

                        if USE_BETA:
                            bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                            ut = tl.sum(Hp0 * k0[:, None] + Hp1 * k1[:, None] + Hp2 * k2[:, None] + Hp3 * k3[:, None], axis=0)
                            bu = bt * ut[None, :]
                            Ht0 = Hp0 - k0[:, None] * bu
                            Ht1 = Hp1 - k1[:, None] * bu
                            Ht2 = Hp2 - k2[:, None] * bu
                            Ht3 = Hp3 - k3[:, None] * bu
                        else:
                            bt = 0.0
                            ut = tl.zeros((DV_PAD,), dtype=tl.float32)
                            Ht0 = Hp0
                            Ht1 = Hp1
                            Ht2 = Hp2
                            Ht3 = Hp3

                        gv = gt * vt[None, :]
                        H0_t = at * Ht0 + k0[:, None] * gv
                        H1_t = at * Ht1 + k1[:, None] * gv
                        H2_t = at * Ht2 + k2[:, None] * gv
                        H3_t = at * Ht3 + k3[:, None] * gv

                        dqp = DQ_ptr + qk_base + t * DK + offs_b * 4
                        tl.store(dqp + 0, tl.sum(H0_t * dyt[None, :], axis=1))
                        tl.store(dqp + 1, tl.sum(H1_t * dyt[None, :], axis=1))
                        tl.store(dqp + 2, tl.sum(H2_t * dyt[None, :], axis=1))
                        tl.store(dqp + 3, tl.sum(H3_t * dyt[None, :], axis=1))

                        dH0 = dH0 + q0[:, None] * dyt[None, :]
                        dH1 = dH1 + q1[:, None] * dyt[None, :]
                        dH2 = dH2 + q2[:, None] * dyt[None, :]
                        dH3 = dH3 + q3[:, None] * dyt[None, :]

                        dHv0 = tl.sum(dH0 * vt[None, :], axis=1)
                        dHv1 = tl.sum(dH1 * vt[None, :], axis=1)
                        dHv2 = tl.sum(dH2 * vt[None, :], axis=1)
                        dHv3 = tl.sum(dH3 * vt[None, :], axis=1)
                        dHk = tl.sum(dH0 * k0[:, None] + dH1 * k1[:, None] + dH2 * k2[:, None] + dH3 * k3[:, None], axis=0)
                        dgt = tl.sum(k0 * dHv0 + k1 * dHv1 + k2 * dHv2 + k3 * dHv3, axis=0)
                        tl.store(DG_ptr + s_base + t, dgt)
                        tl.store(DV_ptr + v_base + t * DV + offs_v, gt * dHk, mask=v_mask)
                        dk0 = gt * dHv0
                        dk1 = gt * dHv1
                        dk2 = gt * dHv2
                        dk3 = gt * dHv3

                        dat = tl.sum(tl.sum(dH0 * Ht0 + dH1 * Ht1 + dH2 * Ht2 + dH3 * Ht3, axis=1), axis=0)
                        tl.store(DA_ptr + s_base + t, dat)

                        dHt0 = at * dH0
                        dHt1 = at * dH1
                        dHt2 = at * dH2
                        dHt3 = at * dH3

                        if USE_BETA:
                            zt = tl.sum(dHt0 * k0[:, None] + dHt1 * k1[:, None] + dHt2 * k2[:, None] + dHt3 * k3[:, None], axis=0)
                            dbt = -tl.sum(zt * ut, axis=0)
                            tl.store(DBETA_ptr + s_base + t, dbt)
                            dk0 = dk0 - bt * (tl.sum(dHt0 * ut[None, :], axis=1) + tl.sum(Hp0 * zt[None, :], axis=1))
                            dk1 = dk1 - bt * (tl.sum(dHt1 * ut[None, :], axis=1) + tl.sum(Hp1 * zt[None, :], axis=1))
                            dk2 = dk2 - bt * (tl.sum(dHt2 * ut[None, :], axis=1) + tl.sum(Hp2 * zt[None, :], axis=1))
                            dk3 = dk3 - bt * (tl.sum(dHt3 * ut[None, :], axis=1) + tl.sum(Hp3 * zt[None, :], axis=1))
                            bz = bt * zt[None, :]
                            dH0 = dHt0 - k0[:, None] * bz
                            dH1 = dHt1 - k1[:, None] * bz
                            dH2 = dHt2 - k2[:, None] * bz
                            dH3 = dHt3 - k3[:, None] * bz
                        else:
                            dH0 = dHt0
                            dH1 = dHt1
                            dH2 = dHt2
                            dH3 = dHt3

                        dkp = DK_ptr + qk_base + t * DK + offs_b * 4
                        tl.store(dkp + 0, dk0)
                        tl.store(dkp + 1, dk1)
                        tl.store(dkp + 2, dk2)
                        tl.store(dkp + 3, dk3)

                if HAS_DHPREV:
                    dp = DHPREV_ptr + ckpt_base + c * DK * DV
                    dH0 = dH0 + tl.load(dp + row0_off, mask=bv_mask, other=0.0).to(tl.float32)
                    dH1 = dH1 + tl.load(dp + row1_off, mask=bv_mask, other=0.0).to(tl.float32)
                    dH2 = dH2 + tl.load(dp + row2_off, mask=bv_mask, other=0.0).to(tl.float32)
                    dH3 = dH3 + tl.load(dp + row3_off, mask=bv_mask, other=0.0).to(tl.float32)

        if HAS_INIT:
            dh0p = DH0_ptr + pid * DK * DV
            tl.store(dh0p + row0_off, dH0, mask=bv_mask)
            tl.store(dh0p + row1_off, dH1, mask=bv_mask)
            tl.store(dh0p + row2_off, dH2, mask=bv_mask)
            tl.store(dh0p + row3_off, dH3, mask=bv_mask)

    class _TritonHolonomyQuatScanFn(torch.autograd.Function):
        """V5 Quaternion-Direct Single-Launch Fused Dual-Fiber Triton CUDA Kernel (0 R/dR HBM!)."""

        @staticmethod
        def forward(ctx, q, k, v, alpha, beta, gamma, qL, qR, H_init, chunk_size: int):
            orig_dtype = v.dtype
            B, T, m, dk = q.shape
            dv = v.shape[-1]
            BM = B * m
            r = dk // 4
            C = chunk_size
            n_chunks = (T + C - 1) // C
            dv_pad = triton.next_power_of_2(max(16, dv))
            use_beta = beta is not None
            m_rot = qL.shape[2] if qL is not None else 0
            m_stat = m - m_rot
            has_init = H_init is not None

            qf = q.permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            kf = k.permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            vf = v.permute(0, 2, 1, 3).reshape(BM, T, dv).contiguous()
            af = alpha.permute(0, 2, 1).reshape(BM, T).contiguous()
            gf = gamma.permute(0, 2, 1).reshape(BM, T).contiguous()
            bf = beta.permute(0, 2, 1).reshape(BM, T).contiguous() if use_beta else af
            qLf = qL.permute(0, 2, 1, 3, 4).reshape(B * m_rot, T, r, 4).contiguous() if m_rot > 0 else qf
            qRf = qR.permute(0, 2, 1, 3, 4).reshape(B * m_rot, T, r, 4).contiguous() if m_rot > 0 else qf
            H0f = H_init.reshape(BM, dk, dv).contiguous() if has_init else qf

            Y = torch.empty(BM, T, dv, device=q.device, dtype=torch.float32)
            H_final = torch.empty(BM, dk, dv, device=q.device, dtype=torch.float32)
            H_ckpts = torch.empty(BM, n_chunks, dk, dv, device=q.device, dtype=torch.float32)

            with torch.cuda.device(q.device):
                if m_rot == 0:
                    _triton_norot_fwd_kernel[(BM,)](
                        qf, kf, vf, af, bf, gf, H0f, Y, H_final, H_ckpts,
                        T,
                        DK=dk, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                        USE_BETA=use_beta, HAS_INIT=has_init,
                    )
                else:
                    _triton_dualfiber_quat_fwd_kernel[(BM,)](
                        qf, kf, vf, af, bf, gf, qLf, qRf, H0f, Y, H_final, H_ckpts,
                        T,
                        M_HEADS=m, M_STAT=m_stat, M_ROT=m_rot,
                        DK=dk, R_BLOCKS=r, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                        USE_BETA=use_beta, HAS_INIT=has_init,
                    )

            H_ckpts_save = H_ckpts.to(orig_dtype)
            ctx.save_for_backward(
                qf, kf, vf, af,
                bf if use_beta else q.new_empty(0),
                gf,
                qLf if m_rot > 0 else q.new_empty(0),
                qRf if m_rot > 0 else q.new_empty(0),
                H_ckpts_save,
            )
            ctx.meta = (B, T, m, m_stat, m_rot, dk, dv, dv_pad, C, n_chunks, use_beta, has_init, orig_dtype)

            Y_out = Y.reshape(B, m, T, dv).permute(0, 2, 1, 3).to(orig_dtype)
            H_final_out = H_final.reshape(B, m, dk, dv).to(orig_dtype)
            H_prev_out = H_ckpts_save.reshape(B, m, n_chunks, dk, dv).permute(0, 2, 1, 3, 4)
            return Y_out, H_final_out, H_prev_out

        @staticmethod
        def backward(ctx, dY_out, dH_final, dH_prev):
            qf, kf, vf, af, bf, gf, qLf, qRf, H_ckpts_s = ctx.saved_tensors
            B, T, m, m_stat, m_rot, dk, dv, dv_pad, C, n_chunks, use_beta, has_init, orig_dtype = ctx.meta
            BM = B * m
            r = dk // 4

            dYf = dY_out.permute(0, 2, 1, 3).reshape(BM, T, dv).contiguous()
            has_dhf = dH_final is not None
            has_dhp = dH_prev is not None
            dHFf = dH_final.reshape(BM, dk, dv).contiguous() if has_dhf else dYf
            dHPf = dH_prev.permute(0, 2, 1, 3, 4).reshape(BM, n_chunks, dk, dv).contiguous() if has_dhp else dYf

            dq = torch.empty(BM, T, dk, device=qf.device, dtype=torch.float32)
            dk_g = torch.empty(BM, T, dk, device=qf.device, dtype=torch.float32)
            dv_g = torch.empty(BM, T, dv, device=qf.device, dtype=torch.float32)
            da = torch.empty(BM, T, device=qf.device, dtype=torch.float32)
            dg = torch.empty(BM, T, device=qf.device, dtype=torch.float32)
            db = torch.empty(BM, T, device=qf.device, dtype=torch.float32) if use_beta else da
            dqL = torch.empty(B * m_rot, T, r, 4, device=qf.device, dtype=torch.float32) if m_rot > 0 else dq
            dqR = torch.empty(B * m_rot, T, r, 4, device=qf.device, dtype=torch.float32) if m_rot > 0 else dq
            dH0 = torch.empty(BM, dk, dv, device=qf.device, dtype=torch.float32) if has_init else dq
            H_buf = torch.empty(BM, C, dk, dv, device=qf.device, dtype=torch.float32)

            with torch.cuda.device(qf.device):
                if m_rot == 0:
                    _triton_norot_bwd_kernel[(BM,)](
                        qf, kf, vf, af, bf if use_beta else af, gf,
                        H_ckpts_s.contiguous(), H_buf, dYf, dHFf, dHPf,
                        dq, dk_g, dv_g, da, db, dg, dH0,
                        T,
                        DK=dk, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                        USE_BETA=use_beta, HAS_INIT=has_init,
                        HAS_DHF=has_dhf, HAS_DHPREV=has_dhp,
                    )
                else:
                    _triton_dualfiber_quat_bwd_kernel[(BM,)](
                        qf, kf, vf, af, bf if use_beta else af, gf, qLf, qRf,
                        H_ckpts_s.contiguous(), H_buf, dYf, dHFf, dHPf,
                        dq, dk_g, dv_g, da, db, dg, dqL, dqR, dH0,
                        T,
                        M_HEADS=m, M_STAT=m_stat, M_ROT=m_rot,
                        DK=dk, R_BLOCKS=r, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                        USE_BETA=use_beta, HAS_INIT=has_init,
                        HAS_DHF=has_dhf, HAS_DHPREV=has_dhp,
                    )

            dq_out = dq.reshape(B, m, T, dk).permute(0, 2, 1, 3).to(orig_dtype)
            dk_out = dk_g.reshape(B, m, T, dk).permute(0, 2, 1, 3).to(orig_dtype)
            dv_out = dv_g.reshape(B, m, T, dv).permute(0, 2, 1, 3).to(orig_dtype)
            da_out = da.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype)
            db_out = db.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype) if use_beta else None
            dg_out = dg.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype)
            dqL_out = dqL.reshape(B, m_rot, T, r, 4).permute(0, 2, 1, 3, 4).to(orig_dtype) if m_rot > 0 else None
            dqR_out = dqR.reshape(B, m_rot, T, r, 4).permute(0, 2, 1, 3, 4).to(orig_dtype) if m_rot > 0 else None
            dH0_out = dH0.reshape(B, m, dk, dv).to(orig_dtype) if has_init else None
            return dq_out, dk_out, dv_out, da_out, db_out, dg_out, dqL_out, dqR_out, dH0_out, None


def flash_holonomy_quat_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor | None,
    gamma: torch.Tensor,
    qL: torch.Tensor | None,
    qR: torch.Tensor | None,
    H_init: torch.Tensor | None = None,
    chunk_size: int = 32,
    force_pytorch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """V5 Quaternion-Direct Zero-Matrix Entry Point: eliminates `spin4_to_matrix`, `R` & `dR` HBM tensors!

    Args:
        qL, qR: (B, T, m_rot, r, 4) unit quaternions, or None for no rotation (DeltaNet / Mamba).
    """
    dk = q.shape[-1]
    if (not force_pytorch) and is_triton_enabled(q, dk):
        return _TritonHolonomyQuatScanFn.apply(q, k, v, alpha, beta, gamma, qL, qR, H_init, chunk_size)
    return _FactoredHolonomyQuatTorchFn.apply(q, k, v, alpha, beta, gamma, qL, qR, H_init, chunk_size)


# ---------------------------------------------------------------------------
# 5. V6.1 Single-Factor Null-Hypothesis Kernel: Decoupled Erase/Write Dual-Key DeltaNet
#    H_t = alpha_t * (I - beta_t * k_e * k_e^T) * H_{t-1} + gamma_t * k_w * v_t^T
# ---------------------------------------------------------------------------

class _FactoredDualKeyTorchFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k_e, k_w, v, alpha, beta, gamma, H_init, chunk_size: int):
        orig_dtype = v.dtype
        B, T, m, dk = q.shape
        dv = v.shape[-1]
        n_chunks = (T + chunk_size - 1) // chunk_size
        has_init = H_init is not None

        qf = q.float()
        kef = k_e.float()
        kwf = k_w.float()
        vf = v.float()
        af = alpha.float()
        bf = beta.float()
        gf = gamma.float()

        H = H_init.float().clone() if has_init else torch.zeros(B, m, dk, dv, device=q.device, dtype=torch.float32)
        Y = torch.empty(B, T, m, dv, device=q.device, dtype=torch.float32)
        H_ckpts = torch.empty(B, n_chunks, m, dk, dv, device=q.device, dtype=torch.float32)

        for t in range(T):
            if t % chunk_size == 0:
                H_ckpts[:, t // chunk_size] = H
            ke_t = kef[:, t]
            kw_t = kwf[:, t]
            vt = vf[:, t]
            qt = qf[:, t]
            at = af[:, t, :, None, None]
            bt = bf[:, t, :, None, None]
            gt = gf[:, t, :, None, None]

            ut = torch.einsum("bmk,bmkv->bmv", ke_t, H)
            Ht = H - bt * (ke_t.unsqueeze(-1) * ut.unsqueeze(-2))
            H = at * Ht + gt * (kw_t.unsqueeze(-1) * vt.unsqueeze(-2))
            Y[:, t] = torch.einsum("bmk,bmkv->bmv", qt, H)

        H_ckpts_s = H_ckpts.to(orig_dtype)
        ctx.save_for_backward(q, k_e, k_w, v, alpha, beta, gamma, H_ckpts_s)
        ctx.meta = (chunk_size, has_init, orig_dtype)
        return Y.to(orig_dtype), H.to(orig_dtype), H_ckpts_s

    @staticmethod
    def backward(ctx, dY_out, dH_final, dH_prev):
        q, k_e, k_w, v, alpha, beta, gamma, H_ckpts_s = ctx.saved_tensors
        chunk_size, has_init, orig_dtype = ctx.meta
        B, T, m, dk = q.shape
        dv = v.shape[-1]
        n_chunks = H_ckpts_s.shape[1]

        qf, kef, kwf, vf = q.float(), k_e.float(), k_w.float(), v.float()
        af, bf, gf = alpha.float(), beta.float(), gamma.float()
        dYf = dY_out.float()

        dH = dH_final.float().clone() if dH_final is not None else torch.zeros(B, m, dk, dv, device=q.device, dtype=torch.float32)
        dq = torch.empty_like(qf)
        dke = torch.empty_like(kef)
        dkw = torch.empty_like(kwf)
        dv_g = torch.empty_like(vf)
        da = torch.empty_like(af)
        db = torch.empty_like(bf)
        dg = torch.empty_like(gf)

        for c in range(n_chunks - 1, -1, -1):
            t0 = c * chunk_size
            t1 = min(T, t0 + chunk_size)
            clen = t1 - t0
            H_cur = H_ckpts_s[:, c].float()
            H_hist = [None] * clen
            for lt in range(clen):
                t = t0 + lt
                H_hist[lt] = H_cur
                ke_t, kw_t, vt = kef[:, t], kwf[:, t], vf[:, t]
                at, bt, gt = af[:, t, :, None, None], bf[:, t, :, None, None], gf[:, t, :, None, None]
                ut = torch.einsum("bmk,bmkv->bmv", ke_t, H_cur)
                Ht = H_cur - bt * (ke_t.unsqueeze(-1) * ut.unsqueeze(-2))
                H_cur = at * Ht + gt * (kw_t.unsqueeze(-1) * vt.unsqueeze(-2))

            for lt in range(clen - 1, -1, -1):
                t = t0 + lt
                Hp = H_hist[lt]
                ke_t, kw_t, vt, qt, dyt = kef[:, t], kwf[:, t], vf[:, t], qf[:, t], dYf[:, t]
                at, bt, gt = af[:, t, :, None, None], bf[:, t, :, None, None], gf[:, t, :, None, None]

                ut = torch.einsum("bmk,bmkv->bmv", ke_t, Hp)
                Ht = Hp - bt * (ke_t.unsqueeze(-1) * ut.unsqueeze(-2))
                H_t = at * Ht + gt * (kw_t.unsqueeze(-1) * vt.unsqueeze(-2))

                dq[:, t] = torch.einsum("bmkv,bmv->bmk", H_t, dyt)
                dH = dH + qt.unsqueeze(-1) * dyt.unsqueeze(-2)

                dHv = torch.einsum("bmkv,bmv->bmk", dH, vt)
                dHkw = torch.einsum("bmkv,bmk->bmv", dH, kw_t)
                dg[:, t] = (kw_t * dHv).sum(dim=-1)
                dv_g[:, t] = gf[:, t].unsqueeze(-1) * dHkw
                dkw[:, t] = gf[:, t].unsqueeze(-1) * dHv

                da[:, t] = (dH * Ht).sum(dim=(-1, -2))
                dHt = at * dH

                zt = torch.einsum("bmkv,bmk->bmv", dHt, ke_t)
                db[:, t] = -(zt * ut).sum(dim=-1)
                dke[:, t] = -bf[:, t].unsqueeze(-1) * (
                    torch.einsum("bmkv,bmv->bmk", dHt, ut) + torch.einsum("bmkv,bmv->bmk", Hp, zt)
                )
                dH = dHt - bt * (ke_t.unsqueeze(-1) * zt.unsqueeze(-2))

            if dH_prev is not None:
                dH = dH + dH_prev[:, c].float()

        return (
            dq.to(orig_dtype),
            dke.to(orig_dtype),
            dkw.to(orig_dtype),
            dv_g.to(orig_dtype),
            da.to(orig_dtype),
            db.to(orig_dtype),
            dg.to(orig_dtype),
            dH.to(orig_dtype) if has_init else None,
            None,
        )


if _HAS_TRITON:

    @triton.jit
    def _triton_dualkey_fwd_kernel(
        Q_ptr, KE_ptr, KW_ptr, V_ptr, A_ptr, BETA_ptr, G_ptr,
        H0_ptr, Y_ptr, HF_ptr, HCKPT_ptr,
        T,
        DK: tl.constexpr,
        DV: tl.constexpr,
        DV_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_k = tl.arange(0, DK)
        offs_v = tl.arange(0, DV_PAD)
        v_mask = offs_v < DV
        kv_mask = v_mask[None, :]

        if HAS_INIT:
            H = tl.load(
                H0_ptr + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                mask=kv_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            H = tl.zeros((DK, DV_PAD), dtype=tl.float32)

        qk_base = pid * T * DK
        v_base = pid * T * DV
        s_base = pid * T
        ckpt_base = pid * N_CHUNKS * DK * DV

        for t in range(T):
            if (t % CHUNK) == 0:
                c_idx = t // CHUNK
                tl.store(
                    HCKPT_ptr + ckpt_base + c_idx * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                    H,
                    mask=kv_mask,
                )
            qt = tl.load(Q_ptr + qk_base + t * DK + offs_k).to(tl.float32)
            ket = tl.load(KE_ptr + qk_base + t * DK + offs_k).to(tl.float32)
            kwt = tl.load(KW_ptr + qk_base + t * DK + offs_k).to(tl.float32)
            vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
            at = tl.load(A_ptr + s_base + t).to(tl.float32)
            bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
            gt = tl.load(G_ptr + s_base + t).to(tl.float32)

            u = tl.sum(H * ket[:, None], axis=0)
            H_tilde = H - bt * ket[:, None] * u[None, :]
            H = at * H_tilde + gt * kwt[:, None] * vt[None, :]
            yt = tl.sum(H * qt[:, None], axis=0)
            tl.store(Y_ptr + v_base + t * DV + offs_v, yt, mask=v_mask)

        tl.store(HF_ptr + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :], H, mask=kv_mask)

    @triton.jit
    def _triton_dualkey_bwd_kernel(
        Q_ptr, KE_ptr, KW_ptr, V_ptr, A_ptr, BETA_ptr, G_ptr,
        HCKPT_ptr, HBUF_ptr, DY_ptr, DHF_ptr, DHPREV_ptr,
        DQ_ptr, DKE_ptr, DKW_ptr, DV_ptr, DA_ptr, DBETA_ptr, DG_ptr, DH0_ptr,
        T,
        DK: tl.constexpr,
        DV: tl.constexpr,
        DV_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        HAS_INIT: tl.constexpr,
        HAS_DHF: tl.constexpr,
        HAS_DHPREV: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_k = tl.arange(0, DK)
        offs_v = tl.arange(0, DV_PAD)
        v_mask = offs_v < DV
        kv_mask = v_mask[None, :]

        qk_base = pid * T * DK
        v_base = pid * T * DV
        s_base = pid * T
        ckpt_base = pid * N_CHUNKS * DK * DV
        buf_base = pid * CHUNK * DK * DV

        if HAS_DHF:
            dH = tl.load(
                DHF_ptr + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                mask=kv_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            dH = tl.zeros((DK, DV_PAD), dtype=tl.float32)

        for rev_c in range(N_CHUNKS):
            c = N_CHUNKS - 1 - rev_c
            t0 = c * CHUNK
            t1 = tl.minimum(T, t0 + CHUNK)
            clen = t1 - t0

            H_cur = tl.load(
                HCKPT_ptr + ckpt_base + c * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                mask=kv_mask,
                other=0.0,
            ).to(tl.float32)

            for lt in range(CHUNK):
                if lt < clen:
                    t = t0 + lt
                    tl.store(
                        HBUF_ptr + buf_base + lt * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                        H_cur,
                        mask=kv_mask,
                    )
                    ket = tl.load(KE_ptr + qk_base + t * DK + offs_k).to(tl.float32)
                    kwt = tl.load(KW_ptr + qk_base + t * DK + offs_k).to(tl.float32)
                    vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                    at = tl.load(A_ptr + s_base + t).to(tl.float32)
                    bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                    gt = tl.load(G_ptr + s_base + t).to(tl.float32)
                    u = tl.sum(H_cur * ket[:, None], axis=0)
                    Ht = H_cur - bt * ket[:, None] * u[None, :]
                    H_cur = at * Ht + gt * kwt[:, None] * vt[None, :]

            for rev_lt in range(CHUNK):
                lt = CHUNK - 1 - rev_lt
                if lt < clen:
                    t = t0 + lt
                    H_prev_t = tl.load(
                        HBUF_ptr + buf_base + lt * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                        mask=kv_mask,
                        other=0.0,
                    ).to(tl.float32)
                    qt = tl.load(Q_ptr + qk_base + t * DK + offs_k).to(tl.float32)
                    ket = tl.load(KE_ptr + qk_base + t * DK + offs_k).to(tl.float32)
                    kwt = tl.load(KW_ptr + qk_base + t * DK + offs_k).to(tl.float32)
                    vt = tl.load(V_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)
                    at = tl.load(A_ptr + s_base + t).to(tl.float32)
                    bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                    gt = tl.load(G_ptr + s_base + t).to(tl.float32)
                    dyt = tl.load(DY_ptr + v_base + t * DV + offs_v, mask=v_mask, other=0.0).to(tl.float32)

                    ut = tl.sum(H_prev_t * ket[:, None], axis=0)
                    H_tilde = H_prev_t - bt * ket[:, None] * ut[None, :]
                    H_t = at * H_tilde + gt * kwt[:, None] * vt[None, :]

                    dqt = tl.sum(H_t * dyt[None, :], axis=1)
                    tl.store(DQ_ptr + qk_base + t * DK + offs_k, dqt)
                    dH = dH + qt[:, None] * dyt[None, :]

                    dH_v = tl.sum(dH * vt[None, :], axis=1)
                    dH_kw = tl.sum(dH * kwt[:, None], axis=0)
                    dgt = tl.sum(kwt * dH_v, axis=0)
                    tl.store(DG_ptr + s_base + t, dgt)
                    tl.store(DV_ptr + v_base + t * DV + offs_v, gt * dH_kw, mask=v_mask)
                    tl.store(DKW_ptr + qk_base + t * DK + offs_k, gt * dH_v)

                    dat = tl.sum(tl.sum(dH * H_tilde, axis=1), axis=0)
                    tl.store(DA_ptr + s_base + t, dat)
                    dH_tilde = at * dH

                    zt = tl.sum(dH_tilde * ket[:, None], axis=0)
                    wt = tl.sum(dH_tilde * ut[None, :], axis=1)
                    Hz = tl.sum(H_prev_t * zt[None, :], axis=1)
                    dbt = -tl.sum(zt * ut, axis=0)
                    tl.store(DBETA_ptr + s_base + t, dbt)
                    tl.store(DKE_ptr + qk_base + t * DK + offs_k, -bt * (wt + Hz))
                    dH = dH_tilde - bt * ket[:, None] * zt[None, :]

            if HAS_DHPREV:
                dH_p = tl.load(
                    DHPREV_ptr + ckpt_base + c * DK * DV + offs_k[:, None] * DV + offs_v[None, :],
                    mask=kv_mask,
                    other=0.0,
                ).to(tl.float32)
                dH = dH + dH_p

        if HAS_INIT:
            tl.store(DH0_ptr + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :], dH, mask=kv_mask)

    class _TritonDualKeyScanFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k_e, k_w, v, alpha, beta, gamma, H_init, chunk_size: int):
            orig_dtype = v.dtype
            B, T, m, dk = q.shape
            dv = v.shape[-1]
            BM = B * m
            C = chunk_size
            n_chunks = (T + C - 1) // C
            dv_pad = triton.next_power_of_2(max(16, dv))
            has_init = H_init is not None

            qf = q.permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            kef = k_e.permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            kwf = k_w.permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            vf = v.permute(0, 2, 1, 3).reshape(BM, T, dv).contiguous()
            af = alpha.permute(0, 2, 1).reshape(BM, T).contiguous()
            bf = beta.permute(0, 2, 1).reshape(BM, T).contiguous()
            gf = gamma.permute(0, 2, 1).reshape(BM, T).contiguous()
            H0f = H_init.reshape(BM, dk, dv).contiguous() if has_init else qf

            Y = torch.empty(BM, T, dv, device=q.device, dtype=torch.float32)
            H_final = torch.empty(BM, dk, dv, device=q.device, dtype=torch.float32)
            H_ckpts = torch.empty(BM, n_chunks, dk, dv, device=q.device, dtype=torch.float32)

            with torch.cuda.device(q.device):
                _triton_dualkey_fwd_kernel[(BM,)](
                    qf, kef, kwf, vf, af, bf, gf, H0f, Y, H_final, H_ckpts,
                    T, DK=dk, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks, HAS_INIT=has_init,
                )

            H_ckpts_save = H_ckpts.to(orig_dtype)
            ctx.save_for_backward(qf, kef, kwf, vf, af, bf, gf, H_ckpts_save)
            ctx.meta = (B, T, m, dk, dv, dv_pad, C, n_chunks, has_init, orig_dtype)
            return (
                Y.reshape(B, m, T, dv).permute(0, 2, 1, 3).to(orig_dtype),
                H_final.reshape(B, m, dk, dv).to(orig_dtype),
                H_ckpts_save.reshape(B, m, n_chunks, dk, dv).permute(0, 2, 1, 3, 4),
            )

        @staticmethod
        def backward(ctx, dY_out, dH_final, dH_prev):
            qf, kef, kwf, vf, af, bf, gf, H_ckpts_s = ctx.saved_tensors
            B, T, m, dk, dv, dv_pad, C, n_chunks, has_init, orig_dtype = ctx.meta
            BM = B * m

            dYf = dY_out.permute(0, 2, 1, 3).reshape(BM, T, dv).contiguous()
            has_dhf = dH_final is not None
            has_dhp = dH_prev is not None
            dHFf = dH_final.reshape(BM, dk, dv).contiguous() if has_dhf else dYf
            dHPf = dH_prev.permute(0, 2, 1, 3, 4).reshape(BM, n_chunks, dk, dv).contiguous() if has_dhp else dYf

            dq = torch.empty(BM, T, dk, device=qf.device, dtype=torch.float32)
            dke = torch.empty(BM, T, dk, device=qf.device, dtype=torch.float32)
            dkw = torch.empty(BM, T, dk, device=qf.device, dtype=torch.float32)
            dv_g = torch.empty(BM, T, dv, device=qf.device, dtype=torch.float32)
            da = torch.empty(BM, T, device=qf.device, dtype=torch.float32)
            db = torch.empty(BM, T, device=qf.device, dtype=torch.float32)
            dg = torch.empty(BM, T, device=qf.device, dtype=torch.float32)
            dH0 = torch.empty(BM, dk, dv, device=qf.device, dtype=torch.float32) if has_init else dq
            H_buf = torch.empty(BM, C, dk, dv, device=qf.device, dtype=torch.float32)

            with torch.cuda.device(qf.device):
                _triton_dualkey_bwd_kernel[(BM,)](
                    qf, kef, kwf, vf, af, bf, gf,
                    H_ckpts_s.contiguous(), H_buf, dYf, dHFf, dHPf,
                    dq, dke, dkw, dv_g, da, db, dg, dH0,
                    T, DK=dk, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                    HAS_INIT=has_init, HAS_DHF=has_dhf, HAS_DHPREV=has_dhp,
                )

            return (
                dq.reshape(B, m, T, dk).permute(0, 2, 1, 3).to(orig_dtype),
                dke.reshape(B, m, T, dk).permute(0, 2, 1, 3).to(orig_dtype),
                dkw.reshape(B, m, T, dk).permute(0, 2, 1, 3).to(orig_dtype),
                dv_g.reshape(B, m, T, dv).permute(0, 2, 1, 3).to(orig_dtype),
                da.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype),
                db.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype),
                dg.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype),
                dH0.reshape(B, m, dk, dv).to(orig_dtype) if has_init else None,
                None,
            )


def flash_dual_key_scan(
    q: torch.Tensor,
    k_e: torch.Tensor,
    k_w: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    H_init: torch.Tensor | None = None,
    chunk_size: int = 32,
    force_pytorch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """V6.1 Fused Decoupled Erase/Write Dual-Key DeltaNet Scan (Triton GPU + Exact PyTorch fallback)."""
    dk = q.shape[-1]
    if (not force_pytorch) and is_triton_enabled(q, dk):
        return _TritonDualKeyScanFn.apply(q, k_e, k_w, v, alpha, beta, gamma, H_init, chunk_size)
    return _FactoredDualKeyTorchFn.apply(q, k_e, k_w, v, alpha, beta, gamma, H_init, chunk_size)


# ---------------------------------------------------------------------------
# 6. V6.2 Fused Triton Quaternion Prefix Product Scan (Zero Hillis-Steele Overhead!)
#    Computes Q[:, t] = q_hat[:, t] * ... * q_hat[:, 0] * q_init_hat for t = 0..T-1
#    with exact analytical O(1)-memory S^3 reverse-adjoint backward!
# ---------------------------------------------------------------------------

class _QuatPrefixScanTorchFn(torch.autograd.Function):
    """Exact analytical PyTorch reference matching `_triton_quat_prefix_{fwd,bwd}_kernel` bit-for-bit."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, q_init: torch.Tensor | None):
        qf = q.float()
        B, T, N, _ = qf.shape
        has_init = q_init is not None
        if has_init:
            qif = q_init.float()
            ni = qif.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            p = qif / ni
        else:
            qif = qf.new_empty(0)
            p = qf.new_zeros(B, N, 4)
            p[..., 0] = 1.0

        Q = torch.empty_like(qf)
        pw, px, py, pz = p.unbind(-1)
        for t in range(T):
            u = qf[:, t]
            nu = u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            aw, ax, ay, az = (u / nu).unbind(-1)
            rw = aw * pw - ax * px - ay * py - az * pz
            rx = aw * px + ax * pw + ay * pz - az * py
            ry = aw * py - ax * pz + ay * pw + az * px
            rz = aw * pz + ax * py - ay * px + az * pw
            nr = (rw * rw + rx * rx + ry * ry + rz * rz).sqrt().clamp_min(1e-8)
            pw, px, py, pz = rw / nr, rx / nr, ry / nr, rz / nr
            Q[:, t, :, 0] = pw
            Q[:, t, :, 1] = px
            Q[:, t, :, 2] = py
            Q[:, t, :, 3] = pz

        ctx.save_for_backward(qf, qif, Q)
        ctx.has_init = has_init
        return Q

    @staticmethod
    def backward(ctx, dQ: torch.Tensor):
        qf, qif, Q = ctx.saved_tensors
        has_init = ctx.has_init
        B, T, N, _ = qf.shape
        dQf = dQ.float()
        dq = torch.empty_like(qf)

        if has_init:
            ni = qif.norm(dim=-1).clamp_min(1e-8)
            iw, ix, iy, iz = (qif / ni.unsqueeze(-1)).unbind(-1)
        else:
            ni = None
            iw = qf.new_ones(B, N)
            ix = qf.new_zeros(B, N)
            iy = qf.new_zeros(B, N)
            iz = qf.new_zeros(B, N)

        gw = qf.new_zeros(B, N)
        gx = qf.new_zeros(B, N)
        gy = qf.new_zeros(B, N)
        gz = qf.new_zeros(B, N)

        cw, cx, cy, cz = Q[:, T - 1].unbind(-1)
        for t in range(T - 1, -1, -1):
            dw_t, dx_t, dy_t, dz_t = dQf[:, t].unbind(-1)
            gw = gw + dw_t
            gx = gx + dx_t
            gy = gy + dy_t
            gz = gz + dz_t

            # Exact tangent projection onto S^3 at Q[t]
            dot_c = gw * cw + gx * cx + gy * cy + gz * cz
            gw = gw - dot_c * cw
            gx = gx - dot_c * cx
            gy = gy - dot_c * cy
            gz = gz - dot_c * cz

            u = qf[:, t]
            nu = u.norm(dim=-1).clamp_min(1e-8)
            aw, ax, ay, az = (u / nu.unsqueeze(-1)).unbind(-1)

            if t > 0:
                pw, px, py, pz = Q[:, t - 1].unbind(-1)
            else:
                pw, px, py, pz = iw, ix, iy, iz

            # da = g * conj(Q_prev)
            daw = gw * pw + gx * px + gy * py + gz * pz
            dax = -gw * px + gx * pw - gy * pz + gz * py
            day = -gw * py + gx * pz + gy * pw - gz * px
            daz = -gw * pz - gx * py + gy * px + gz * pw

            dot_a = daw * aw + dax * ax + day * ay + daz * az
            dq[:, t, :, 0] = (daw - dot_a * aw) / nu
            dq[:, t, :, 1] = (dax - dot_a * ax) / nu
            dq[:, t, :, 2] = (day - dot_a * ay) / nu
            dq[:, t, :, 3] = (daz - dot_a * az) / nu

            # g_next = conj(a) * g
            ngw = aw * gw + ax * gx + ay * gy + az * gz
            ngx = aw * gx - ax * gw - ay * gz + az * gy
            ngy = aw * gy + ax * gz - ay * gw - az * gx
            ngz = aw * gz - ax * gy + ay * gx - az * gw
            gw, gx, gy, gz = ngw, ngx, ngy, ngz
            cw, cx, cy, cz = pw, px, py, pz

        if has_init:
            dot_i = gw * iw + gx * ix + gy * iy + gz * iz
            dqi = torch.stack(
                [
                    (gw - dot_i * iw) / ni,
                    (gx - dot_i * ix) / ni,
                    (gy - dot_i * iy) / ni,
                    (gz - dot_i * iz) / ni,
                ],
                dim=-1,
            )
        else:
            dqi = None
        return dq, dqi


if _HAS_TRITON:

    @triton.jit
    def _triton_quat_prefix_fwd_kernel(
        q_ptr,      # (B, T, N, 4) float32 contiguous
        qi_ptr,     # (B, N, 4) float32 contiguous (unused if not HAS_INIT)
        Q_ptr,      # (B, T, N, 4) float32 contiguous output
        T,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        """V6.2 Single-Launch Register-Resident Causal Unit-Quaternion Prefix Product Kernel."""
        pid_b = tl.program_id(0)
        pid_n = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_n = n_offs < N

        stride_t = N * 4
        base_b = pid_b * T * stride_t + n_offs * 4

        if HAS_INIT:
            base_i = pid_b * stride_t + n_offs * 4
            iw = tl.load(qi_ptr + base_i + 0, mask=m_n, other=1.0).to(tl.float32)
            ix = tl.load(qi_ptr + base_i + 1, mask=m_n, other=0.0).to(tl.float32)
            iy = tl.load(qi_ptr + base_i + 2, mask=m_n, other=0.0).to(tl.float32)
            iz = tl.load(qi_ptr + base_i + 3, mask=m_n, other=0.0).to(tl.float32)
            ni = tl.maximum(tl.sqrt(iw * iw + ix * ix + iy * iy + iz * iz), 1e-8)
            pw = iw / ni
            px = ix / ni
            py = iy / ni
            pz = iz / ni
        else:
            pw = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            px = tl.zeros([BLOCK_N], dtype=tl.float32)
            py = tl.zeros([BLOCK_N], dtype=tl.float32)
            pz = tl.zeros([BLOCK_N], dtype=tl.float32)

        for t in range(T):
            off = base_b + t * stride_t
            uw = tl.load(q_ptr + off + 0, mask=m_n, other=1.0).to(tl.float32)
            ux = tl.load(q_ptr + off + 1, mask=m_n, other=0.0).to(tl.float32)
            uy = tl.load(q_ptr + off + 2, mask=m_n, other=0.0).to(tl.float32)
            uz = tl.load(q_ptr + off + 3, mask=m_n, other=0.0).to(tl.float32)
            nu = tl.maximum(tl.sqrt(uw * uw + ux * ux + uy * uy + uz * uz), 1e-8)
            aw = uw / nu
            ax = ux / nu
            ay = uy / nu
            az = uz / nu

            rw = aw * pw - ax * px - ay * py - az * pz
            rx = aw * px + ax * pw + ay * pz - az * py
            ry = aw * py - ax * pz + ay * pw + az * px
            rz = aw * pz + ax * py - ay * px + az * pw
            nr = tl.maximum(tl.sqrt(rw * rw + rx * rx + ry * ry + rz * rz), 1e-8)
            pw = rw / nr
            px = rx / nr
            py = ry / nr
            pz = rz / nr

            tl.store(Q_ptr + off + 0, pw, mask=m_n)
            tl.store(Q_ptr + off + 1, px, mask=m_n)
            tl.store(Q_ptr + off + 2, py, mask=m_n)
            tl.store(Q_ptr + off + 3, pz, mask=m_n)

    @triton.jit
    def _triton_quat_prefix_bwd_kernel(
        q_ptr,      # (B, T, N, 4) float32 contiguous
        qi_ptr,     # (B, N, 4) float32 contiguous
        Q_ptr,      # (B, T, N, 4) float32 contiguous (saved forward output)
        dQ_ptr,     # (B, T, N, 4) float32 contiguous
        dq_ptr,     # (B, T, N, 4) float32 contiguous output
        dqi_ptr,    # (B, N, 4) float32 contiguous output
        T,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        """V6.2 Single-Launch Exact S^3 Reverse-Adjoint Backward Kernel (Zero Intermediate HBM!)."""
        pid_b = tl.program_id(0)
        pid_n = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_n = n_offs < N

        stride_t = N * 4
        base_b = pid_b * T * stride_t + n_offs * 4

        if HAS_INIT:
            base_i = pid_b * stride_t + n_offs * 4
            iw_r = tl.load(qi_ptr + base_i + 0, mask=m_n, other=1.0).to(tl.float32)
            ix_r = tl.load(qi_ptr + base_i + 1, mask=m_n, other=0.0).to(tl.float32)
            iy_r = tl.load(qi_ptr + base_i + 2, mask=m_n, other=0.0).to(tl.float32)
            iz_r = tl.load(qi_ptr + base_i + 3, mask=m_n, other=0.0).to(tl.float32)
            ni = tl.maximum(tl.sqrt(iw_r * iw_r + ix_r * ix_r + iy_r * iy_r + iz_r * iz_r), 1e-8)
            iw = iw_r / ni
            ix = ix_r / ni
            iy = iy_r / ni
            iz = iz_r / ni
        else:
            ni = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            iw = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            ix = tl.zeros([BLOCK_N], dtype=tl.float32)
            iy = tl.zeros([BLOCK_N], dtype=tl.float32)
            iz = tl.zeros([BLOCK_N], dtype=tl.float32)

        gw = tl.zeros([BLOCK_N], dtype=tl.float32)
        gx = tl.zeros([BLOCK_N], dtype=tl.float32)
        gy = tl.zeros([BLOCK_N], dtype=tl.float32)
        gz = tl.zeros([BLOCK_N], dtype=tl.float32)

        off_last = base_b + (T - 1) * stride_t
        cw = tl.load(Q_ptr + off_last + 0, mask=m_n, other=1.0).to(tl.float32)
        cx = tl.load(Q_ptr + off_last + 1, mask=m_n, other=0.0).to(tl.float32)
        cy = tl.load(Q_ptr + off_last + 2, mask=m_n, other=0.0).to(tl.float32)
        cz = tl.load(Q_ptr + off_last + 3, mask=m_n, other=0.0).to(tl.float32)

        for rev in range(T):
            t = T - 1 - rev
            off = base_b + t * stride_t

            gw = gw + tl.load(dQ_ptr + off + 0, mask=m_n, other=0.0).to(tl.float32)
            gx = gx + tl.load(dQ_ptr + off + 1, mask=m_n, other=0.0).to(tl.float32)
            gy = gy + tl.load(dQ_ptr + off + 2, mask=m_n, other=0.0).to(tl.float32)
            gz = gz + tl.load(dQ_ptr + off + 3, mask=m_n, other=0.0).to(tl.float32)

            dot_c = gw * cw + gx * cx + gy * cy + gz * cz
            gw = gw - dot_c * cw
            gx = gx - dot_c * cx
            gy = gy - dot_c * cy
            gz = gz - dot_c * cz

            uw = tl.load(q_ptr + off + 0, mask=m_n, other=1.0).to(tl.float32)
            ux = tl.load(q_ptr + off + 1, mask=m_n, other=0.0).to(tl.float32)
            uy = tl.load(q_ptr + off + 2, mask=m_n, other=0.0).to(tl.float32)
            uz = tl.load(q_ptr + off + 3, mask=m_n, other=0.0).to(tl.float32)
            nu = tl.maximum(tl.sqrt(uw * uw + ux * ux + uy * uy + uz * uz), 1e-8)
            aw = uw / nu
            ax = ux / nu
            ay = uy / nu
            az = uz / nu

            if t > 0:
                off_p = base_b + (t - 1) * stride_t
                pw = tl.load(Q_ptr + off_p + 0, mask=m_n, other=1.0).to(tl.float32)
                px = tl.load(Q_ptr + off_p + 1, mask=m_n, other=0.0).to(tl.float32)
                py = tl.load(Q_ptr + off_p + 2, mask=m_n, other=0.0).to(tl.float32)
                pz = tl.load(Q_ptr + off_p + 3, mask=m_n, other=0.0).to(tl.float32)
            else:
                pw = iw
                px = ix
                py = iy
                pz = iz

            daw = gw * pw + gx * px + gy * py + gz * pz
            dax = -gw * px + gx * pw - gy * pz + gz * py
            day = -gw * py + gx * pz + gy * pw - gz * px
            daz = -gw * pz - gx * py + gy * px + gz * pw

            dot_a = daw * aw + dax * ax + day * ay + daz * az
            tl.store(dq_ptr + off + 0, (daw - dot_a * aw) / nu, mask=m_n)
            tl.store(dq_ptr + off + 1, (dax - dot_a * ax) / nu, mask=m_n)
            tl.store(dq_ptr + off + 2, (day - dot_a * ay) / nu, mask=m_n)
            tl.store(dq_ptr + off + 3, (daz - dot_a * az) / nu, mask=m_n)

            ngw = aw * gw + ax * gx + ay * gy + az * gz
            ngx = aw * gx - ax * gw - ay * gz + az * gy
            ngy = aw * gy + ax * gz - ay * gw - az * gx
            ngz = aw * gz - ax * gy + ay * gx - az * gw
            gw = ngw
            gx = ngx
            gy = ngy
            gz = ngz
            cw = pw
            cx = px
            cy = py
            cz = pz

        if HAS_INIT:
            base_i = pid_b * stride_t + n_offs * 4
            dot_i = gw * iw + gx * ix + gy * iy + gz * iz
            tl.store(dqi_ptr + base_i + 0, (gw - dot_i * iw) / ni, mask=m_n)
            tl.store(dqi_ptr + base_i + 1, (gx - dot_i * ix) / ni, mask=m_n)
            tl.store(dqi_ptr + base_i + 2, (gy - dot_i * iy) / ni, mask=m_n)
            tl.store(dqi_ptr + base_i + 3, (gz - dot_i * iz) / ni, mask=m_n)

    class _TritonQuatPrefixScanFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q: torch.Tensor, q_init: torch.Tensor | None):
            qf = q.float().contiguous()
            B, T, N, _ = qf.shape
            has_init = q_init is not None
            qif = q_init.float().contiguous() if has_init else qf
            Q = torch.empty_like(qf)

            block_n = 8
            grid = (B, (N + block_n - 1) // block_n)
            with torch.cuda.device(qf.device):
                _triton_quat_prefix_fwd_kernel[grid](
                    qf, qif, Q, T, N=N, BLOCK_N=block_n, HAS_INIT=has_init,
                )

            ctx.save_for_backward(qf, qif if has_init else qf.new_empty(0), Q)
            ctx.meta = (B, T, N, block_n, has_init)
            return Q

        @staticmethod
        def backward(ctx, dQ: torch.Tensor):
            qf, qif, Q = ctx.saved_tensors
            B, T, N, block_n, has_init = ctx.meta
            dQf = dQ.float().contiguous()
            dq = torch.empty_like(qf)
            dqi = torch.empty(B, N, 4, device=qf.device, dtype=torch.float32) if has_init else dq

            grid = (B, (N + block_n - 1) // block_n)
            with torch.cuda.device(qf.device):
                _triton_quat_prefix_bwd_kernel[grid](
                    qf, qif if has_init else qf, Q, dQf, dq, dqi,
                    T, N=N, BLOCK_N=block_n, HAS_INIT=has_init,
                )
            return dq, (dqi if has_init else None)


def is_triton_prefix_enabled(q: torch.Tensor) -> bool:
    return _can_use_triton(q) and q.shape[1] > 1


def flash_quaternion_prefix_product(
    q: torch.Tensor,
    q_init: torch.Tensor | None = None,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """V6.2 Fused Triton Unit-Quaternion Inclusive Prefix Product (O(1) autograd HBM, exact S^3 adjoint)."""
    if (not force_pytorch) and is_triton_prefix_enabled(q):
        return _TritonQuatPrefixScanFn.apply(q, q_init)
    return _QuatPrefixScanTorchFn.apply(q, q_init)


def flash_quaternion_prefix_product_pair(
    qL: torch.Tensor,
    qR: torch.Tensor,
    qL_init: torch.Tensor | None = None,
    qR_init: torch.Tensor | None = None,
    force_pytorch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused prefix scan for a Spin(4) dual-quaternion pair (qL, qR) stacked along batch."""
    B = qL.shape[0]
    q_cat = torch.cat([qL, qR], dim=0)
    qi_cat = torch.cat([qL_init, qR_init], dim=0) if (qL_init is not None and qR_init is not None) else None
    Q_cat = flash_quaternion_prefix_product(q_cat, qi_cat, force_pytorch=force_pytorch)
    return Q_cat[:B], Q_cat[B:]


# ---------------------------------------------------------------------------
# 7. V7-Continuous Fused Closed-Loop Spin(4) State-Dependent Holonomy Scan
#
#    Recurrence per 4D Spin(4) block (zero redundant tanh; exact S^3 adjoint):
#      w_t = C_{L,t-1} * p_hat_t * conj(C_{R,t-1})
#      z_t = <u_hat_t, w_t>  in [-1, 1]
#      s_t = 1 + gamma_t * z_t
#      q_{L,t} = qexp(s_t * v_{L,t}),   q_{R,t} = qexp(s_t * v_{R,t})
#      C_{L,t} = norm(q_{L,t} * C_{L,t-1}),  C_{R,t} = norm(q_{R,t} * C_{R,t-1})
#
#    Returns (qL, qR, CL, CR):
#      - (qL, qR) drives downstream associative memory H_t rotation
#      - (CL, CR) is reused directly by Gauge-RoPE SWA (zero duplicate prefix scan!)
#      - gamma_t == 0 strictly recovers open-loop V6.2 forward, streaming, & gradients!
# ---------------------------------------------------------------------------

def _qexp_f32_stable(vx: torch.Tensor, vy: torch.Tensor, vz: torch.Tensor):
    th2 = vx * vx + vy * vy + vz * vz
    # Autograd through cos(sqrt(th2)) would form 0/0 at the identity.
    # cos(sqrt(tiny)) rounds to exactly 1. Keep the original th2 in the
    # sinc polynomial so the imaginary-part derivative remains I at zero.
    th = torch.sqrt(th2.clamp_min(torch.finfo(th2.dtype).tiny))
    sinc = torch.where(
        th > 0.05,
        torch.sin(th) / th.clamp_min(0.05),
        1.0 - th2 / 6.0 + (th2 * th2) / 120.0,
    )
    return torch.cos(th), sinc * vx, sinc * vy, sinc * vz


def _qexp_bwd_f32_stable(
    vx: torch.Tensor, vy: torch.Tensor, vz: torch.Tensor,
    dqw: torch.Tensor, dqx: torch.Tensor, dqy: torch.Tensor, dqz: torch.Tensor,
):
    th2 = vx * vx + vy * vy + vz * vz
    th = torch.sqrt(th2.clamp_min(torch.finfo(th2.dtype).tiny))
    sinc = torch.where(
        th > 0.05,
        torch.sin(th) / th.clamp_min(0.05),
        1.0 - th2 / 6.0 + (th2 * th2) / 120.0,
    )
    psi = torch.where(
        th > 0.05,
        (th * torch.cos(th) - torch.sin(th)) / (th2 * th).clamp_min(1.25e-4),
        -1.0 / 3.0 + th2 / 30.0 - (th2 * th2) / 840.0,
    )
    dot_v = dqx * vx + dqy * vy + dqz * vz
    c_rad = psi * dot_v - sinc * dqw
    return sinc * dqx + c_rad * vx, sinc * dqy + c_rad * vy, sinc * dqz + c_rad * vz


_ScanObserver = Callable[[str, dict[str, torch.Tensor]], None]
_v7_observer: ContextVar[_ScanObserver | None] = ContextVar("v7_scan_observer", default=None)


@contextmanager
def capture_v7_scan(callback: _ScanObserver) -> Iterator[None]:
    """Observe scans started in this scope, including their subsequent backward.

    The callback receives detached FP32 views, which must be treated as read-only.
    The backward event includes the incoming output gradients and a (B,T,N)
    trace of the largest absolute carry component across the L/R quaternions.
    Index t is the carry sent to the previous frame by transition t, so the
    first failure in reverse sweep order has the largest nonfinite t.
    """
    token = _v7_observer.set(callback)
    try:
        yield
    finally:
        _v7_observer.reset(token)


def _observe_v7(callback: _ScanObserver, event: str, **tensors: torch.Tensor) -> None:
    callback(event, {key: value.detach() for key, value in tensors.items()})


class _ClosedLoopSpin4TorchFn(torch.autograd.Function):
    """Exact analytical PyTorch reference matching `_triton_closed_loop_spin4_{fwd,bwd}_kernel` bit-for-bit."""

    @staticmethod
    def forward(
        ctx,
        gen: torch.Tensor,       # (B, T, N, 6)
        u_hat: torch.Tensor,     # (B, T, N, 4) unitized
        p_hat: torch.Tensor,     # (B, T, N, 4) unitized
        gamma_fb: torch.Tensor,  # (B, T, N)
        CL_init: torch.Tensor | None,
        CR_init: torch.Tensor | None,
    ):
        gf = gen.float()
        uf = u_hat.float()
        pf = p_hat.float()
        gfb = gamma_fb.float()
        B, T, N, _ = gf.shape
        has_init = (CL_init is not None) and (CR_init is not None)

        if has_init:
            cLi = CL_init.float()
            cRi = CR_init.float()
            cLi_n = cLi / cLi.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            cRi_n = cRi / cRi.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            pLw, pLx, pLy, pLz = cLi_n.unbind(-1)
            pRw, pRx, pRy, pRz = cRi_n.unbind(-1)
        else:
            cLi = gf.new_empty(0)
            cRi = gf.new_empty(0)
            pLw = gf.new_ones(B, N)
            pLx = gf.new_zeros(B, N)
            pLy = gf.new_zeros(B, N)
            pLz = gf.new_zeros(B, N)
            pRw = gf.new_ones(B, N)
            pRx = gf.new_zeros(B, N)
            pRy = gf.new_zeros(B, N)
            pRz = gf.new_zeros(B, N)

        qL_out = gf.new_empty(B, T, N, 4)
        qR_out = gf.new_empty(B, T, N, 4)
        CL_out = gf.new_empty(B, T, N, 4)
        CR_out = gf.new_empty(B, T, N, 4)

        for t in range(T):
            uw, ux, uy, uz = uf[:, t].unbind(-1)
            pw, px, py, pz = pf[:, t].unbind(-1)
            # h = C_{L,t-1} * p_hat
            hw = pLw * pw - pLx * px - pLy * py - pLz * pz
            hx = pLw * px + pLx * pw + pLy * pz - pLz * py
            hy = pLw * py - pLx * pz + pLy * pw + pLz * px
            hz = pLw * pz + pLx * py - pLy * px + pLz * pw
            # w = h * conj(C_{R,t-1})
            ww = hw * pRw + hx * pRx + hy * pRy + hz * pRz
            wx = -hw * pRx + hx * pRw - hy * pRz + hz * pRy
            wy = -hw * pRy + hx * pRz + hy * pRw - hz * pRx
            wz = -hw * pRz - hx * pRy + hy * pRx + hz * pRw

            z_t = uw * ww + ux * wx + uy * wy + uz * wz
            s_t = 1.0 + gfb[:, t] * z_t

            vLx, vLy, vLz, vRx, vRy, vRz = gf[:, t].unbind(-1)
            qLw, qLx, qLy, qLz = _qexp_f32_stable(s_t * vLx, s_t * vLy, s_t * vLz)
            qRw, qRx, qRy, qRz = _qexp_f32_stable(s_t * vRx, s_t * vRy, s_t * vRz)

            qL_out[:, t, :, 0] = qLw
            qL_out[:, t, :, 1] = qLx
            qL_out[:, t, :, 2] = qLy
            qL_out[:, t, :, 3] = qLz
            qR_out[:, t, :, 0] = qRw
            qR_out[:, t, :, 1] = qRx
            qR_out[:, t, :, 2] = qRy
            qR_out[:, t, :, 3] = qRz

            # C_t = norm(q_t * C_{t-1})
            rLw = qLw * pLw - qLx * pLx - qLy * pLy - qLz * pLz
            rLx = qLw * pLx + qLx * pLw + qLy * pLz - qLz * pLy
            rLy = qLw * pLy - qLx * pLz + qLy * pLw + qLz * pLx
            rLz = qLw * pLz + qLx * pLy - qLy * pLx + qLz * pLw
            nL = torch.sqrt(rLw * rLw + rLx * rLx + rLy * rLy + rLz * rLz).clamp_min(1e-8)
            pLw, pLx, pLy, pLz = rLw / nL, rLx / nL, rLy / nL, rLz / nL

            rRw = qRw * pRw - qRx * pRx - qRy * pRy - qRz * pRz
            rRx = qRw * pRx + qRx * pRw + qRy * pRz - qRz * pRy
            rRy = qRw * pRy - qRx * pRz + qRy * pRw + qRz * pRx
            rRz = qRw * pRz + qRx * pRy - qRy * pRx + qRz * pRw
            nR = torch.sqrt(rRw * rRw + rRx * rRx + rRy * rRy + rRz * rRz).clamp_min(1e-8)
            pRw, pRx, pRy, pRz = rRw / nR, rRx / nR, rRy / nR, rRz / nR

            CL_out[:, t, :, 0] = pLw
            CL_out[:, t, :, 1] = pLx
            CL_out[:, t, :, 2] = pLy
            CL_out[:, t, :, 3] = pLz
            CR_out[:, t, :, 0] = pRw
            CR_out[:, t, :, 1] = pRx
            CR_out[:, t, :, 2] = pRy
            CR_out[:, t, :, 3] = pRz

        ctx.save_for_backward(gf, uf, pf, gfb, cLi, cRi, CL_out, CR_out)
        ctx.has_init = has_init
        ctx.observer = _v7_observer.get()
        if ctx.observer is not None:
            _observe_v7(ctx.observer, "forward", gen=gf, u_hat=uf, p_hat=pf, gamma_fb=gfb,
                        qL=qL_out, qR=qR_out, CL=CL_out, CR=CR_out)
        return qL_out, qR_out, CL_out, CR_out

    @staticmethod
    def backward(ctx, dqL: torch.Tensor, dqR: torch.Tensor, dCL: torch.Tensor, dCR: torch.Tensor):
        gf, uf, pf, gfb, cLi, cRi, CL_out, CR_out = ctx.saved_tensors
        has_init = ctx.has_init
        B, T, N, _ = gf.shape

        dqLf = dqL.float() if dqL is not None else gf.new_zeros(B, T, N, 4)
        dqRf = dqR.float() if dqR is not None else gf.new_zeros(B, T, N, 4)
        dCLf = dCL.float() if dCL is not None else gf.new_zeros(B, T, N, 4)
        dCRf = dCR.float() if dCR is not None else gf.new_zeros(B, T, N, 4)

        dgen = gf.new_empty(B, T, N, 6)
        du = gf.new_empty(B, T, N, 4)
        dp = gf.new_empty(B, T, N, 4)
        dgfb = gf.new_empty(B, T, N)
        adjoint = gf.new_empty(B, T, N) if ctx.observer is not None else None

        if has_init:
            nLi = cLi.norm(dim=-1).clamp_min(1e-8)
            nRi = cRi.norm(dim=-1).clamp_min(1e-8)
            iLw, iLx, iLy, iLz = (cLi / nLi.unsqueeze(-1)).unbind(-1)
            iRw, iRx, iRy, iRz = (cRi / nRi.unsqueeze(-1)).unbind(-1)
        else:
            nLi = nRi = None
            iLw = gf.new_ones(B, N)
            iLx = gf.new_zeros(B, N)
            iLy = gf.new_zeros(B, N)
            iLz = gf.new_zeros(B, N)
            iRw = gf.new_ones(B, N)
            iRx = gf.new_zeros(B, N)
            iRy = gf.new_zeros(B, N)
            iRz = gf.new_zeros(B, N)

        gLw = gf.new_zeros(B, N)
        gLx = gf.new_zeros(B, N)
        gLy = gf.new_zeros(B, N)
        gLz = gf.new_zeros(B, N)
        gRw = gf.new_zeros(B, N)
        gRx = gf.new_zeros(B, N)
        gRy = gf.new_zeros(B, N)
        gRz = gf.new_zeros(B, N)

        for t in range(T - 1, -1, -1):
            cLw, cLx, cLy, cLz = CL_out[:, t].unbind(-1)
            cRw, cRx, cRy, cRz = CR_out[:, t].unbind(-1)

            gLw = gLw + dCLf[:, t, :, 0]
            gLx = gLx + dCLf[:, t, :, 1]
            gLy = gLy + dCLf[:, t, :, 2]
            gLz = gLz + dCLf[:, t, :, 3]
            dot_cL = gLw * cLw + gLx * cLx + gLy * cLy + gLz * cLz
            gLw = gLw - dot_cL * cLw
            gLx = gLx - dot_cL * cLx
            gLy = gLy - dot_cL * cLy
            gLz = gLz - dot_cL * cLz

            gRw = gRw + dCRf[:, t, :, 0]
            gRx = gRx + dCRf[:, t, :, 1]
            gRy = gRy + dCRf[:, t, :, 2]
            gRz = gRz + dCRf[:, t, :, 3]
            dot_cR = gRw * cRw + gRx * cRx + gRy * cRy + gRz * cRz
            gRw = gRw - dot_cR * cRw
            gRx = gRx - dot_cR * cRx
            gRy = gRy - dot_cR * cRy
            gRz = gRz - dot_cR * cRz

            if t > 0:
                pLw, pLx, pLy, pLz = CL_out[:, t - 1].unbind(-1)
                pRw, pRx, pRy, pRz = CR_out[:, t - 1].unbind(-1)
            else:
                pLw, pLx, pLy, pLz = iLw, iLx, iLy, iLz
                pRw, pRx, pRy, pRz = iRw, iRx, iRy, iRz

            uw, ux, uy, uz = uf[:, t].unbind(-1)
            pw, px, py, pz = pf[:, t].unbind(-1)
            gam = gfb[:, t]
            vLx, vLy, vLz, vRx, vRy, vRz = gf[:, t].unbind(-1)

            # Recompute step forward intermediates (zero extra HBM!)
            hw = pLw * pw - pLx * px - pLy * py - pLz * pz
            hx = pLw * px + pLx * pw + pLy * pz - pLz * py
            hy = pLw * py - pLx * pz + pLy * pw + pLz * px
            hz = pLw * pz + pLx * py - pLy * px + pLz * pw

            ww = hw * pRw + hx * pRx + hy * pRy + hz * pRz
            wx = -hw * pRx + hx * pRw - hy * pRz + hz * pRy
            wy = -hw * pRy + hx * pRz + hy * pRw - hz * pRx
            wz = -hw * pRz - hx * pRy + hy * pRx + hz * pRw

            z_t = uw * ww + ux * wx + uy * wy + uz * wz
            s_t = 1.0 + gam * z_t

            aLx, aLy, aLz = s_t * vLx, s_t * vLy, s_t * vLz
            aRx, aRy, aRz = s_t * vRx, s_t * vRy, s_t * vRz
            qLw, qLx, qLy, qLz = _qexp_f32_stable(aLx, aLy, aLz)
            qRw, qRx, qRy, qRz = _qexp_f32_stable(aRx, aRy, aRz)

            # Gradient wrt qL, qR: external dq + g * conj(C_{t-1})
            bar_qLw = dqLf[:, t, :, 0] + (gLw * pLw + gLx * pLx + gLy * pLy + gLz * pLz)
            bar_qLx = dqLf[:, t, :, 1] + (-gLw * pLx + gLx * pLw - gLy * pLz + gLz * pLy)
            bar_qLy = dqLf[:, t, :, 2] + (-gLw * pLy + gLx * pLz + gLy * pLw - gLz * pLx)
            bar_qLz = dqLf[:, t, :, 3] + (-gLw * pLz - gLx * pLy + gLy * pLx + gLz * pLw)

            bar_qRw = dqRf[:, t, :, 0] + (gRw * pRw + gRx * pRx + gRy * pRy + gRz * pRz)
            bar_qRx = dqRf[:, t, :, 1] + (-gRw * pRx + gRx * pRw - gRy * pRz + gRz * pRy)
            bar_qRy = dqRf[:, t, :, 2] + (-gRw * pRy + gRx * pRz + gRy * pRw - gRz * pRx)
            bar_qRz = dqRf[:, t, :, 3] + (-gRw * pRz - gRx * pRy + gRy * pRx + gRz * pRw)

            daLx, daLy, daLz = _qexp_bwd_f32_stable(aLx, aLy, aLz, bar_qLw, bar_qLx, bar_qLy, bar_qLz)
            daRx, daRy, daRz = _qexp_bwd_f32_stable(aRx, aRy, aRz, bar_qRw, bar_qRx, bar_qRy, bar_qRz)

            dgen[:, t, :, 0] = s_t * daLx
            dgen[:, t, :, 1] = s_t * daLy
            dgen[:, t, :, 2] = s_t * daLz
            dgen[:, t, :, 3] = s_t * daRx
            dgen[:, t, :, 4] = s_t * daRy
            dgen[:, t, :, 5] = s_t * daRz

            ds_t = daLx * vLx + daLy * vLy + daLz * vLz + daRx * vRx + daRy * vRy + daRz * vRz
            dgfb[:, t] = ds_t * z_t
            dz_t = ds_t * gam

            du[:, t, :, 0] = dz_t * ww
            du[:, t, :, 1] = dz_t * wx
            du[:, t, :, 2] = dz_t * wy
            du[:, t, :, 3] = dz_t * wz

            gww, gwx, gwy, gwz = dz_t * uw, dz_t * ux, dz_t * uy, dz_t * uz

            # g_h = g_w * P_R
            ghw = gww * pRw - gwx * pRx - gwy * pRy - gwz * pRz
            ghx = gww * pRx + gwx * pRw + gwy * pRz - gwz * pRy
            ghy = gww * pRy - gwx * pRz + gwy * pRw + gwz * pRx
            ghz = gww * pRz + gwx * pRy - gwy * pRx + gwz * pRw

            # dp = conj(P_L) * g_h
            dp[:, t, :, 0] = pLw * ghw + pLx * ghx + pLy * ghy + pLz * ghz
            dp[:, t, :, 1] = pLw * ghx - pLx * ghw - pLy * ghz + pLz * ghy
            dp[:, t, :, 2] = pLw * ghy + pLx * ghz - pLy * ghw - pLz * ghx
            dp[:, t, :, 3] = pLw * ghz - pLx * ghy + pLy * ghx - pLz * ghw

            # Feedback path into P_L: g_h * conj(p_hat)
            fbLw = ghw * pw + ghx * px + ghy * py + ghz * pz
            fbLx = -ghw * px + ghx * pw - ghy * pz + ghz * py
            fbLy = -ghw * py + ghx * pz + ghy * pw - ghz * px
            fbLz = -ghw * pz - ghx * py + ghy * px + ghz * pw

            # Feedback path into P_R: conj(g_w) * h
            fbRw = gww * hw + gwx * hx + gwy * hy + gwz * hz
            fbRx = gww * hx - gwx * hw - gwy * hz + gwz * hy
            fbRy = gww * hy + gwx * hz - gwy * hw - gwz * hx
            fbRz = gww * hz - gwx * hy + gwy * hx - gwz * hw

            # Product path into P_L, P_R: conj(q_t) * g + fb
            ngLw = (qLw * gLw + qLx * gLx + qLy * gLy + qLz * gLz) + fbLw
            ngLx = (qLw * gLx - qLx * gLw - qLy * gLz + qLz * gLy) + fbLx
            ngLy = (qLw * gLy + qLx * gLz - qLy * gLw - qLz * gLx) + fbLy
            ngLz = (qLw * gLz - qLx * gLy + qLy * gLx - qLz * gLw) + fbLz

            ngRw = (qRw * gRw + qRx * gRx + qRy * gRy + qRz * gRz) + fbRw
            ngRx = (qRw * gRx - qRx * gRw - qRy * gRz + qRz * gRy) + fbRx
            ngRy = (qRw * gRy + qRx * gRz - qRy * gRw - qRz * gRx) + fbRy
            ngRz = (qRw * gRz - qRx * gRy + qRy * gRx - qRz * gRw) + fbRz

            gLw, gLx, gLy, gLz = ngLw, ngLx, ngLy, ngLz
            gRw, gRx, gRy, gRz = ngRw, ngRx, ngRy, ngRz
            if adjoint is not None:
                carry = torch.stack((gLw, gLx, gLy, gLz, gRw, gRx, gRy, gRz), dim=-1)
                adjoint[:, t] = carry.abs().amax(dim=-1)

        if has_init:
            dot_iL = gLw * iLw + gLx * iLx + gLy * iLy + gLz * iLz
            dcLi = torch.stack(
                [
                    (gLw - dot_iL * iLw) / nLi,
                    (gLx - dot_iL * iLx) / nLi,
                    (gLy - dot_iL * iLy) / nLi,
                    (gLz - dot_iL * iLz) / nLi,
                ],
                dim=-1,
            )
            dot_iR = gRw * iRw + gRx * iRx + gRy * iRy + gRz * iRz
            dcRi = torch.stack(
                [
                    (gRw - dot_iR * iRw) / nRi,
                    (gRx - dot_iR * iRx) / nRi,
                    (gRy - dot_iR * iRy) / nRi,
                    (gRz - dot_iR * iRz) / nRi,
                ],
                dim=-1,
            )
        else:
            dcLi = dcRi = None

        if ctx.observer is not None:
            _observe_v7(ctx.observer, "backward", adjoint=adjoint, dCL=dCLf, dCR=dCRf,
                        dqL=dqLf, dqR=dqRf, dgen=dgen, dgamma_fb=dgfb)
        return dgen, du, dp, dgfb, dcLi, dcRi


if _HAS_TRITON:

    @triton.jit
    def _triton_closed_loop_spin4_fwd_kernel(
        gen_ptr,    # (B, T, N, 6) f32
        u_ptr,      # (B, T, N, 4) f32 (unitized)
        p_ptr,      # (B, T, N, 4) f32 (unitized)
        gfb_ptr,    # (B, T, N)    f32
        cLi_ptr,    # (B, N, 4)    f32
        cRi_ptr,    # (B, N, 4)    f32
        qL_ptr,     # (B, T, N, 4) f32 out
        qR_ptr,     # (B, T, N, 4) f32 out
        CL_ptr,     # (B, T, N, 4) f32 out
        CR_ptr,     # (B, T, N, 4) f32 out
        T,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        """V7-Continuous Single-Launch Register-Resident Closed-Loop Spin(4) Forward Kernel."""
        pid_b = tl.program_id(0)
        pid_n = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_n = n_offs < N

        st4 = N * 4
        st6 = N * 6
        base4 = pid_b * T * st4 + n_offs * 4
        base6 = pid_b * T * st6 + n_offs * 6
        base1 = pid_b * T * N + n_offs

        if HAS_INIT:
            bi4 = pid_b * st4 + n_offs * 4
            pLw = tl.load(cLi_ptr + bi4 + 0, mask=m_n, other=1.0).to(tl.float32)
            pLx = tl.load(cLi_ptr + bi4 + 1, mask=m_n, other=0.0).to(tl.float32)
            pLy = tl.load(cLi_ptr + bi4 + 2, mask=m_n, other=0.0).to(tl.float32)
            pLz = tl.load(cLi_ptr + bi4 + 3, mask=m_n, other=0.0).to(tl.float32)
            nLi = tl.maximum(tl.sqrt(pLw * pLw + pLx * pLx + pLy * pLy + pLz * pLz), 1e-8)
            pLw = pLw / nLi
            pLx = pLx / nLi
            pLy = pLy / nLi
            pLz = pLz / nLi

            pRw = tl.load(cRi_ptr + bi4 + 0, mask=m_n, other=1.0).to(tl.float32)
            pRx = tl.load(cRi_ptr + bi4 + 1, mask=m_n, other=0.0).to(tl.float32)
            pRy = tl.load(cRi_ptr + bi4 + 2, mask=m_n, other=0.0).to(tl.float32)
            pRz = tl.load(cRi_ptr + bi4 + 3, mask=m_n, other=0.0).to(tl.float32)
            nRi = tl.maximum(tl.sqrt(pRw * pRw + pRx * pRx + pRy * pRy + pRz * pRz), 1e-8)
            pRw = pRw / nRi
            pRx = pRx / nRi
            pRy = pRy / nRi
            pRz = pRz / nRi
        else:
            pLw = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            pLx = tl.zeros([BLOCK_N], dtype=tl.float32)
            pLy = tl.zeros([BLOCK_N], dtype=tl.float32)
            pLz = tl.zeros([BLOCK_N], dtype=tl.float32)
            pRw = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            pRx = tl.zeros([BLOCK_N], dtype=tl.float32)
            pRy = tl.zeros([BLOCK_N], dtype=tl.float32)
            pRz = tl.zeros([BLOCK_N], dtype=tl.float32)

        for t in range(T):
            o4 = base4 + t * st4
            o6 = base6 + t * st6
            o1 = base1 + t * N

            uw = tl.load(u_ptr + o4 + 0, mask=m_n, other=1.0).to(tl.float32)
            ux = tl.load(u_ptr + o4 + 1, mask=m_n, other=0.0).to(tl.float32)
            uy = tl.load(u_ptr + o4 + 2, mask=m_n, other=0.0).to(tl.float32)
            uz = tl.load(u_ptr + o4 + 3, mask=m_n, other=0.0).to(tl.float32)

            pw = tl.load(p_ptr + o4 + 0, mask=m_n, other=1.0).to(tl.float32)
            px = tl.load(p_ptr + o4 + 1, mask=m_n, other=0.0).to(tl.float32)
            py = tl.load(p_ptr + o4 + 2, mask=m_n, other=0.0).to(tl.float32)
            pz = tl.load(p_ptr + o4 + 3, mask=m_n, other=0.0).to(tl.float32)

            gam = tl.load(gfb_ptr + o1, mask=m_n, other=0.0).to(tl.float32)

            hw = pLw * pw - pLx * px - pLy * py - pLz * pz
            hx = pLw * px + pLx * pw + pLy * pz - pLz * py
            hy = pLw * py - pLx * pz + pLy * pw + pLz * px
            hz = pLw * pz + pLx * py - pLy * px + pLz * pw

            ww = hw * pRw + hx * pRx + hy * pRy + hz * pRz
            wx = -hw * pRx + hx * pRw - hy * pRz + hz * pRy
            wy = -hw * pRy + hx * pRz + hy * pRw - hz * pRx
            wz = -hw * pRz - hx * pRy + hy * pRx + hz * pRw

            z_t = uw * ww + ux * wx + uy * wy + uz * wz
            s_t = 1.0 + gam * z_t

            vLx = tl.load(gen_ptr + o6 + 0, mask=m_n, other=0.0).to(tl.float32)
            vLy = tl.load(gen_ptr + o6 + 1, mask=m_n, other=0.0).to(tl.float32)
            vLz = tl.load(gen_ptr + o6 + 2, mask=m_n, other=0.0).to(tl.float32)
            vRx = tl.load(gen_ptr + o6 + 3, mask=m_n, other=0.0).to(tl.float32)
            vRy = tl.load(gen_ptr + o6 + 4, mask=m_n, other=0.0).to(tl.float32)
            vRz = tl.load(gen_ptr + o6 + 5, mask=m_n, other=0.0).to(tl.float32)

            aLx = s_t * vLx
            aLy = s_t * vLy
            aLz = s_t * vLz
            thL2 = aLx * aLx + aLy * aLy + aLz * aLz
            thL = tl.sqrt(thL2)
            sincL = tl.where(thL > 0.05, tl.sin(thL) / tl.maximum(thL, 0.05), 1.0 - thL2 / 6.0 + (thL2 * thL2) / 120.0)
            qLw = tl.cos(thL)
            qLx = sincL * aLx
            qLy = sincL * aLy
            qLz = sincL * aLz

            aRx = s_t * vRx
            aRy = s_t * vRy
            aRz = s_t * vRz
            thR2 = aRx * aRx + aRy * aRy + aRz * aRz
            thR = tl.sqrt(thR2)
            sincR = tl.where(thR > 0.05, tl.sin(thR) / tl.maximum(thR, 0.05), 1.0 - thR2 / 6.0 + (thR2 * thR2) / 120.0)
            qRw = tl.cos(thR)
            qRx = sincR * aRx
            qRy = sincR * aRy
            qRz = sincR * aRz

            tl.store(qL_ptr + o4 + 0, qLw, mask=m_n)
            tl.store(qL_ptr + o4 + 1, qLx, mask=m_n)
            tl.store(qL_ptr + o4 + 2, qLy, mask=m_n)
            tl.store(qL_ptr + o4 + 3, qLz, mask=m_n)
            tl.store(qR_ptr + o4 + 0, qRw, mask=m_n)
            tl.store(qR_ptr + o4 + 1, qRx, mask=m_n)
            tl.store(qR_ptr + o4 + 2, qRy, mask=m_n)
            tl.store(qR_ptr + o4 + 3, qRz, mask=m_n)

            rLw = qLw * pLw - qLx * pLx - qLy * pLy - qLz * pLz
            rLx = qLw * pLx + qLx * pLw + qLy * pLz - qLz * pLy
            rLy = qLw * pLy - qLx * pLz + qLy * pLw + qLz * pLx
            rLz = qLw * pLz + qLx * pLy - qLy * pLx + qLz * pLw
            nL = tl.maximum(tl.sqrt(rLw * rLw + rLx * rLx + rLy * rLy + rLz * rLz), 1e-8)
            pLw = rLw / nL
            pLx = rLx / nL
            pLy = rLy / nL
            pLz = rLz / nL

            rRw = qRw * pRw - qRx * pRx - qRy * pRy - qRz * pRz
            rRx = qRw * pRx + qRx * pRw + qRy * pRz - qRz * pRy
            rRy = qRw * pRy - qRx * pRz + qRy * pRw + qRz * pRx
            rRz = qRw * pRz + qRx * pRy - qRy * pRx + qRz * pRw
            nR = tl.maximum(tl.sqrt(rRw * rRw + rRx * rRx + rRy * rRy + rRz * rRz), 1e-8)
            pRw = rRw / nR
            pRx = rRx / nR
            pRy = rRy / nR
            pRz = rRz / nR

            tl.store(CL_ptr + o4 + 0, pLw, mask=m_n)
            tl.store(CL_ptr + o4 + 1, pLx, mask=m_n)
            tl.store(CL_ptr + o4 + 2, pLy, mask=m_n)
            tl.store(CL_ptr + o4 + 3, pLz, mask=m_n)
            tl.store(CR_ptr + o4 + 0, pRw, mask=m_n)
            tl.store(CR_ptr + o4 + 1, pRx, mask=m_n)
            tl.store(CR_ptr + o4 + 2, pRy, mask=m_n)
            tl.store(CR_ptr + o4 + 3, pRz, mask=m_n)

    @triton.jit
    def _triton_closed_loop_spin4_bwd_kernel(
        gen_ptr,    # (B, T, N, 6) f32
        u_ptr,      # (B, T, N, 4) f32
        p_ptr,      # (B, T, N, 4) f32
        gfb_ptr,    # (B, T, N)    f32
        cLi_ptr,    # (B, N, 4)    f32
        cRi_ptr,    # (B, N, 4)    f32
        CL_ptr,     # (B, T, N, 4) f32 saved forward
        CR_ptr,     # (B, T, N, 4) f32 saved forward
        dqL_ptr,    # (B, T, N, 4) f32
        dqR_ptr,    # (B, T, N, 4) f32
        dCL_ptr,    # (B, T, N, 4) f32
        dCR_ptr,    # (B, T, N, 4) f32
        dgen_ptr,   # (B, T, N, 6) f32 out
        du_ptr,     # (B, T, N, 4) f32 out
        dp_ptr,     # (B, T, N, 4) f32 out
        dgfb_ptr,   # (B, T, N)    f32 out
        dcLi_ptr,   # (B, N, 4)    f32 out
        dcRi_ptr,   # (B, N, 4)    f32 out
        adjoint_ptr,  # (B, T, N) f32 out, diagnostics only
        T,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_INIT: tl.constexpr,
        CAPTURE: tl.constexpr,
    ):
        """V7-Continuous Single-Launch Exact Reverse-Adjoint Backward Kernel (Zero Intermediate HBM!)."""
        pid_b = tl.program_id(0)
        pid_n = tl.program_id(1)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_n = n_offs < N

        st4 = N * 4
        st6 = N * 6
        base4 = pid_b * T * st4 + n_offs * 4
        base6 = pid_b * T * st6 + n_offs * 6
        base1 = pid_b * T * N + n_offs

        if HAS_INIT:
            bi4 = pid_b * st4 + n_offs * 4
            iLw_r = tl.load(cLi_ptr + bi4 + 0, mask=m_n, other=1.0).to(tl.float32)
            iLx_r = tl.load(cLi_ptr + bi4 + 1, mask=m_n, other=0.0).to(tl.float32)
            iLy_r = tl.load(cLi_ptr + bi4 + 2, mask=m_n, other=0.0).to(tl.float32)
            iLz_r = tl.load(cLi_ptr + bi4 + 3, mask=m_n, other=0.0).to(tl.float32)
            nLi = tl.maximum(tl.sqrt(iLw_r * iLw_r + iLx_r * iLx_r + iLy_r * iLy_r + iLz_r * iLz_r), 1e-8)
            iLw = iLw_r / nLi
            iLx = iLx_r / nLi
            iLy = iLy_r / nLi
            iLz = iLz_r / nLi

            iRw_r = tl.load(cRi_ptr + bi4 + 0, mask=m_n, other=1.0).to(tl.float32)
            iRx_r = tl.load(cRi_ptr + bi4 + 1, mask=m_n, other=0.0).to(tl.float32)
            iRy_r = tl.load(cRi_ptr + bi4 + 2, mask=m_n, other=0.0).to(tl.float32)
            iRz_r = tl.load(cRi_ptr + bi4 + 3, mask=m_n, other=0.0).to(tl.float32)
            nRi = tl.maximum(tl.sqrt(iRw_r * iRw_r + iRx_r * iRx_r + iRy_r * iRy_r + iRz_r * iRz_r), 1e-8)
            iRw = iRw_r / nRi
            iRx = iRx_r / nRi
            iRy = iRy_r / nRi
            iRz = iRz_r / nRi
        else:
            nLi = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            nRi = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            iLw = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            iLx = tl.zeros([BLOCK_N], dtype=tl.float32)
            iLy = tl.zeros([BLOCK_N], dtype=tl.float32)
            iLz = tl.zeros([BLOCK_N], dtype=tl.float32)
            iRw = tl.full([BLOCK_N], 1.0, dtype=tl.float32)
            iRx = tl.zeros([BLOCK_N], dtype=tl.float32)
            iRy = tl.zeros([BLOCK_N], dtype=tl.float32)
            iRz = tl.zeros([BLOCK_N], dtype=tl.float32)

        gLw = tl.zeros([BLOCK_N], dtype=tl.float32)
        gLx = tl.zeros([BLOCK_N], dtype=tl.float32)
        gLy = tl.zeros([BLOCK_N], dtype=tl.float32)
        gLz = tl.zeros([BLOCK_N], dtype=tl.float32)
        gRw = tl.zeros([BLOCK_N], dtype=tl.float32)
        gRx = tl.zeros([BLOCK_N], dtype=tl.float32)
        gRy = tl.zeros([BLOCK_N], dtype=tl.float32)
        gRz = tl.zeros([BLOCK_N], dtype=tl.float32)

        for rev in range(T):
            t = T - 1 - rev
            o4 = base4 + t * st4
            o6 = base6 + t * st6
            o1 = base1 + t * N

            cLw = tl.load(CL_ptr + o4 + 0, mask=m_n, other=1.0).to(tl.float32)
            cLx = tl.load(CL_ptr + o4 + 1, mask=m_n, other=0.0).to(tl.float32)
            cLy = tl.load(CL_ptr + o4 + 2, mask=m_n, other=0.0).to(tl.float32)
            cLz = tl.load(CL_ptr + o4 + 3, mask=m_n, other=0.0).to(tl.float32)

            cRw = tl.load(CR_ptr + o4 + 0, mask=m_n, other=1.0).to(tl.float32)
            cRx = tl.load(CR_ptr + o4 + 1, mask=m_n, other=0.0).to(tl.float32)
            cRy = tl.load(CR_ptr + o4 + 2, mask=m_n, other=0.0).to(tl.float32)
            cRz = tl.load(CR_ptr + o4 + 3, mask=m_n, other=0.0).to(tl.float32)

            gLw = gLw + tl.load(dCL_ptr + o4 + 0, mask=m_n, other=0.0).to(tl.float32)
            gLx = gLx + tl.load(dCL_ptr + o4 + 1, mask=m_n, other=0.0).to(tl.float32)
            gLy = gLy + tl.load(dCL_ptr + o4 + 2, mask=m_n, other=0.0).to(tl.float32)
            gLz = gLz + tl.load(dCL_ptr + o4 + 3, mask=m_n, other=0.0).to(tl.float32)
            dot_cL = gLw * cLw + gLx * cLx + gLy * cLy + gLz * cLz
            gLw = gLw - dot_cL * cLw
            gLx = gLx - dot_cL * cLx
            gLy = gLy - dot_cL * cLy
            gLz = gLz - dot_cL * cLz

            gRw = gRw + tl.load(dCR_ptr + o4 + 0, mask=m_n, other=0.0).to(tl.float32)
            gRx = gRx + tl.load(dCR_ptr + o4 + 1, mask=m_n, other=0.0).to(tl.float32)
            gRy = gRy + tl.load(dCR_ptr + o4 + 2, mask=m_n, other=0.0).to(tl.float32)
            gRz = gRz + tl.load(dCR_ptr + o4 + 3, mask=m_n, other=0.0).to(tl.float32)
            dot_cR = gRw * cRw + gRx * cRx + gRy * cRy + gRz * cRz
            gRw = gRw - dot_cR * cRw
            gRx = gRx - dot_cR * cRx
            gRy = gRy - dot_cR * cRy
            gRz = gRz - dot_cR * cRz

            if t > 0:
                op4 = base4 + (t - 1) * st4
                pLw = tl.load(CL_ptr + op4 + 0, mask=m_n, other=1.0).to(tl.float32)
                pLx = tl.load(CL_ptr + op4 + 1, mask=m_n, other=0.0).to(tl.float32)
                pLy = tl.load(CL_ptr + op4 + 2, mask=m_n, other=0.0).to(tl.float32)
                pLz = tl.load(CL_ptr + op4 + 3, mask=m_n, other=0.0).to(tl.float32)
                pRw = tl.load(CR_ptr + op4 + 0, mask=m_n, other=1.0).to(tl.float32)
                pRx = tl.load(CR_ptr + op4 + 1, mask=m_n, other=0.0).to(tl.float32)
                pRy = tl.load(CR_ptr + op4 + 2, mask=m_n, other=0.0).to(tl.float32)
                pRz = tl.load(CR_ptr + op4 + 3, mask=m_n, other=0.0).to(tl.float32)
            else:
                pLw = iLw
                pLx = iLx
                pLy = iLy
                pLz = iLz
                pRw = iRw
                pRx = iRx
                pRy = iRy
                pRz = iRz

            uw = tl.load(u_ptr + o4 + 0, mask=m_n, other=1.0).to(tl.float32)
            ux = tl.load(u_ptr + o4 + 1, mask=m_n, other=0.0).to(tl.float32)
            uy = tl.load(u_ptr + o4 + 2, mask=m_n, other=0.0).to(tl.float32)
            uz = tl.load(u_ptr + o4 + 3, mask=m_n, other=0.0).to(tl.float32)

            pw = tl.load(p_ptr + o4 + 0, mask=m_n, other=1.0).to(tl.float32)
            px = tl.load(p_ptr + o4 + 1, mask=m_n, other=0.0).to(tl.float32)
            py = tl.load(p_ptr + o4 + 2, mask=m_n, other=0.0).to(tl.float32)
            pz = tl.load(p_ptr + o4 + 3, mask=m_n, other=0.0).to(tl.float32)

            gam = tl.load(gfb_ptr + o1, mask=m_n, other=0.0).to(tl.float32)

            vLx = tl.load(gen_ptr + o6 + 0, mask=m_n, other=0.0).to(tl.float32)
            vLy = tl.load(gen_ptr + o6 + 1, mask=m_n, other=0.0).to(tl.float32)
            vLz = tl.load(gen_ptr + o6 + 2, mask=m_n, other=0.0).to(tl.float32)
            vRx = tl.load(gen_ptr + o6 + 3, mask=m_n, other=0.0).to(tl.float32)
            vRy = tl.load(gen_ptr + o6 + 4, mask=m_n, other=0.0).to(tl.float32)
            vRz = tl.load(gen_ptr + o6 + 5, mask=m_n, other=0.0).to(tl.float32)

            hw = pLw * pw - pLx * px - pLy * py - pLz * pz
            hx = pLw * px + pLx * pw + pLy * pz - pLz * py
            hy = pLw * py - pLx * pz + pLy * pw + pLz * px
            hz = pLw * pz + pLx * py - pLy * px + pLz * pw

            ww = hw * pRw + hx * pRx + hy * pRy + hz * pRz
            wx = -hw * pRx + hx * pRw - hy * pRz + hz * pRy
            wy = -hw * pRy + hx * pRz + hy * pRw - hz * pRx
            wz = -hw * pRz - hx * pRy + hy * pRx + hz * pRw

            z_t = uw * ww + ux * wx + uy * wy + uz * wz
            s_t = 1.0 + gam * z_t

            aLx = s_t * vLx
            aLy = s_t * vLy
            aLz = s_t * vLz
            thL2 = aLx * aLx + aLy * aLy + aLz * aLz
            thL = tl.sqrt(thL2)
            cosL = tl.cos(thL)
            sinL = tl.sin(thL)
            sincL = tl.where(thL > 0.05, sinL / tl.maximum(thL, 0.05), 1.0 - thL2 / 6.0 + (thL2 * thL2) / 120.0)
            psiL = tl.where(thL > 0.05, (thL * cosL - sinL) / tl.maximum(thL2 * thL, 1.25e-4), -1.0 / 3.0 + thL2 / 30.0 - (thL2 * thL2) / 840.0)
            qLw = cosL
            qLx = sincL * aLx
            qLy = sincL * aLy
            qLz = sincL * aLz

            aRx = s_t * vRx
            aRy = s_t * vRy
            aRz = s_t * vRz
            thR2 = aRx * aRx + aRy * aRy + aRz * aRz
            thR = tl.sqrt(thR2)
            cosR = tl.cos(thR)
            sinR = tl.sin(thR)
            sincR = tl.where(thR > 0.05, sinR / tl.maximum(thR, 0.05), 1.0 - thR2 / 6.0 + (thR2 * thR2) / 120.0)
            psiR = tl.where(thR > 0.05, (thR * cosR - sinR) / tl.maximum(thR2 * thR, 1.25e-4), -1.0 / 3.0 + thR2 / 30.0 - (thR2 * thR2) / 840.0)
            qRw = cosR
            qRx = sincR * aRx
            qRy = sincR * aRy
            qRz = sincR * aRz

            bar_qLw = tl.load(dqL_ptr + o4 + 0, mask=m_n, other=0.0).to(tl.float32) + (gLw * pLw + gLx * pLx + gLy * pLy + gLz * pLz)
            bar_qLx = tl.load(dqL_ptr + o4 + 1, mask=m_n, other=0.0).to(tl.float32) + (-gLw * pLx + gLx * pLw - gLy * pLz + gLz * pLy)
            bar_qLy = tl.load(dqL_ptr + o4 + 2, mask=m_n, other=0.0).to(tl.float32) + (-gLw * pLy + gLx * pLz + gLy * pLw - gLz * pLx)
            bar_qLz = tl.load(dqL_ptr + o4 + 3, mask=m_n, other=0.0).to(tl.float32) + (-gLw * pLz - gLx * pLy + gLy * pLx + gLz * pLw)

            bar_qRw = tl.load(dqR_ptr + o4 + 0, mask=m_n, other=0.0).to(tl.float32) + (gRw * pRw + gRx * pRx + gRy * pRy + gRz * pRz)
            bar_qRx = tl.load(dqR_ptr + o4 + 1, mask=m_n, other=0.0).to(tl.float32) + (-gRw * pRx + gRx * pRw - gRy * pRz + gRz * pRy)
            bar_qRy = tl.load(dqR_ptr + o4 + 2, mask=m_n, other=0.0).to(tl.float32) + (-gRw * pRy + gRx * pRz + gRy * pRw - gRz * pRx)
            bar_qRz = tl.load(dqR_ptr + o4 + 3, mask=m_n, other=0.0).to(tl.float32) + (-gRw * pRz - gRx * pRy + gRy * pRx + gRz * pRw)

            dotL_v = bar_qLx * aLx + bar_qLy * aLy + bar_qLz * aLz
            cL_rad = psiL * dotL_v - sincL * bar_qLw
            daLx = sincL * bar_qLx + cL_rad * aLx
            daLy = sincL * bar_qLy + cL_rad * aLy
            daLz = sincL * bar_qLz + cL_rad * aLz

            dotR_v = bar_qRx * aRx + bar_qRy * aRy + bar_qRz * aRz
            cR_rad = psiR * dotR_v - sincR * bar_qRw
            daRx = sincR * bar_qRx + cR_rad * aRx
            daRy = sincR * bar_qRy + cR_rad * aRy
            daRz = sincR * bar_qRz + cR_rad * aRz

            tl.store(dgen_ptr + o6 + 0, s_t * daLx, mask=m_n)
            tl.store(dgen_ptr + o6 + 1, s_t * daLy, mask=m_n)
            tl.store(dgen_ptr + o6 + 2, s_t * daLz, mask=m_n)
            tl.store(dgen_ptr + o6 + 3, s_t * daRx, mask=m_n)
            tl.store(dgen_ptr + o6 + 4, s_t * daRy, mask=m_n)
            tl.store(dgen_ptr + o6 + 5, s_t * daRz, mask=m_n)

            ds_t = daLx * vLx + daLy * vLy + daLz * vLz + daRx * vRx + daRy * vRy + daRz * vRz
            tl.store(dgfb_ptr + o1, ds_t * z_t, mask=m_n)
            dz_t = ds_t * gam

            tl.store(du_ptr + o4 + 0, dz_t * ww, mask=m_n)
            tl.store(du_ptr + o4 + 1, dz_t * wx, mask=m_n)
            tl.store(du_ptr + o4 + 2, dz_t * wy, mask=m_n)
            tl.store(du_ptr + o4 + 3, dz_t * wz, mask=m_n)

            gww = dz_t * uw
            gwx = dz_t * ux
            gwy = dz_t * uy
            gwz = dz_t * uz

            ghw = gww * pRw - gwx * pRx - gwy * pRy - gwz * pRz
            ghx = gww * pRx + gwx * pRw + gwy * pRz - gwz * pRy
            ghy = gww * pRy - gwx * pRz + gwy * pRw + gwz * pRx
            ghz = gww * pRz + gwx * pRy - gwy * pRx + gwz * pRw

            tl.store(dp_ptr + o4 + 0, pLw * ghw + pLx * ghx + pLy * ghy + pLz * ghz, mask=m_n)
            tl.store(dp_ptr + o4 + 1, pLw * ghx - pLx * ghw - pLy * ghz + pLz * ghy, mask=m_n)
            tl.store(dp_ptr + o4 + 2, pLw * ghy + pLx * ghz - pLy * ghw - pLz * ghx, mask=m_n)
            tl.store(dp_ptr + o4 + 3, pLw * ghz - pLx * ghy + pLy * ghx - pLz * ghw, mask=m_n)

            fbLw = ghw * pw + ghx * px + ghy * py + ghz * pz
            fbLx = -ghw * px + ghx * pw - ghy * pz + ghz * py
            fbLy = -ghw * py + ghx * pz + ghy * pw - ghz * px
            fbLz = -ghw * pz - ghx * py + ghy * px + ghz * pw

            fbRw = gww * hw + gwx * hx + gwy * hy + gwz * hz
            fbRx = gww * hx - gwx * hw - gwy * hz + gwz * hy
            fbRy = gww * hy + gwx * hz - gwy * hw - gwz * hx
            fbRz = gww * hz - gwx * hy + gwy * hx - gwz * hw

            ngLw = (qLw * gLw + qLx * gLx + qLy * gLy + qLz * gLz) + fbLw
            ngLx = (qLw * gLx - qLx * gLw - qLy * gLz + qLz * gLy) + fbLx
            ngLy = (qLw * gLy + qLx * gLz - qLy * gLw - qLz * gLx) + fbLy
            ngLz = (qLw * gLz - qLx * gLy + qLy * gLx - qLz * gLw) + fbLz

            ngRw = (qRw * gRw + qRx * gRx + qRy * gRy + qRz * gRz) + fbRw
            ngRx = (qRw * gRx - qRx * gRw - qRy * gRz + qRz * gRy) + fbRx
            ngRy = (qRw * gRy + qRx * gRz - qRy * gRw - qRz * gRx) + fbRy
            ngRz = (qRw * gRz - qRx * gRy + qRy * gRx - qRz * gRw) + fbRz

            gLw = ngLw
            gLx = ngLx
            gLy = ngLy
            gLz = ngLz
            gRw = ngRw
            gRx = ngRx
            gRy = ngRy
            gRz = ngRz

            if CAPTURE:
                # Default tl.maximum can discard a NaN in just one component.
                has_nan = ((gLw != gLw) | (gLx != gLx) | (gLy != gLy) | (gLz != gLz)
                           | (gRw != gRw) | (gRx != gRx) | (gRy != gRy) | (gRz != gRz))
                peak_l = tl.maximum(tl.maximum(tl.abs(gLw), tl.abs(gLx)), tl.maximum(tl.abs(gLy), tl.abs(gLz)))
                peak_r = tl.maximum(tl.maximum(tl.abs(gRw), tl.abs(gRx)), tl.maximum(tl.abs(gRy), tl.abs(gRz)))
                tl.store(adjoint_ptr + o1, tl.where(has_nan, float("nan"), tl.maximum(peak_l, peak_r)), mask=m_n)

        if HAS_INIT:
            bi4 = pid_b * st4 + n_offs * 4
            dot_iL = gLw * iLw + gLx * iLx + gLy * iLy + gLz * iLz
            tl.store(dcLi_ptr + bi4 + 0, (gLw - dot_iL * iLw) / nLi, mask=m_n)
            tl.store(dcLi_ptr + bi4 + 1, (gLx - dot_iL * iLx) / nLi, mask=m_n)
            tl.store(dcLi_ptr + bi4 + 2, (gLy - dot_iL * iLy) / nLi, mask=m_n)
            tl.store(dcLi_ptr + bi4 + 3, (gLz - dot_iL * iLz) / nLi, mask=m_n)

            dot_iR = gRw * iRw + gRx * iRx + gRy * iRy + gRz * iRz
            tl.store(dcRi_ptr + bi4 + 0, (gRw - dot_iR * iRw) / nRi, mask=m_n)
            tl.store(dcRi_ptr + bi4 + 1, (gRx - dot_iR * iRx) / nRi, mask=m_n)
            tl.store(dcRi_ptr + bi4 + 2, (gRy - dot_iR * iRy) / nRi, mask=m_n)
            tl.store(dcRi_ptr + bi4 + 3, (gRz - dot_iR * iRz) / nRi, mask=m_n)

    class _TritonClosedLoopSpin4Fn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            gen: torch.Tensor,
            u_hat: torch.Tensor,
            p_hat: torch.Tensor,
            gamma_fb: torch.Tensor,
            CL_init: torch.Tensor | None,
            CR_init: torch.Tensor | None,
        ):
            gf = gen.float().contiguous()
            uf = u_hat.float().contiguous()
            pf = p_hat.float().contiguous()
            gfb = gamma_fb.float().contiguous()
            B, T, N, _ = gf.shape
            has_init = (CL_init is not None) and (CR_init is not None)
            cLi = CL_init.float().contiguous() if has_init else uf
            cRi = CR_init.float().contiguous() if has_init else pf

            qL = torch.empty(B, T, N, 4, device=gf.device, dtype=torch.float32)
            qR = torch.empty(B, T, N, 4, device=gf.device, dtype=torch.float32)
            CL = torch.empty(B, T, N, 4, device=gf.device, dtype=torch.float32)
            CR = torch.empty(B, T, N, 4, device=gf.device, dtype=torch.float32)

            block_n = 8
            grid = (B, (N + block_n - 1) // block_n)
            with torch.cuda.device(gf.device):
                _triton_closed_loop_spin4_fwd_kernel[grid](
                    gf, uf, pf, gfb, cLi, cRi, qL, qR, CL, CR,
                    T, N=N, BLOCK_N=block_n, HAS_INIT=has_init,
                )

            ctx.save_for_backward(
                gf, uf, pf, gfb,
                cLi if has_init else gf.new_empty(0),
                cRi if has_init else gf.new_empty(0),
                CL, CR,
            )
            ctx.meta = (B, T, N, block_n, has_init)
            ctx.observer = _v7_observer.get()
            if ctx.observer is not None:
                _observe_v7(ctx.observer, "forward", gen=gf, u_hat=uf, p_hat=pf, gamma_fb=gfb,
                            qL=qL, qR=qR, CL=CL, CR=CR)
            return qL, qR, CL, CR

        @staticmethod
        def backward(ctx, dqL: torch.Tensor, dqR: torch.Tensor, dCL: torch.Tensor, dCR: torch.Tensor):
            gf, uf, pf, gfb, cLi, cRi, CL, CR = ctx.saved_tensors
            B, T, N, block_n, has_init = ctx.meta

            dqLf = dqL.float().contiguous() if dqL is not None else torch.zeros_like(CL)
            dqRf = dqR.float().contiguous() if dqR is not None else torch.zeros_like(CR)
            dCLf = dCL.float().contiguous() if dCL is not None else torch.zeros_like(CL)
            dCRf = dCR.float().contiguous() if dCR is not None else torch.zeros_like(CR)

            dgen = torch.empty_like(gf)
            du = torch.empty_like(uf)
            dp = torch.empty_like(pf)
            dgfb = torch.empty_like(gfb)
            dcLi = torch.empty(B, N, 4, device=gf.device, dtype=torch.float32) if has_init else du
            dcRi = torch.empty(B, N, 4, device=gf.device, dtype=torch.float32) if has_init else dp
            capture = ctx.observer is not None
            adjoint = torch.empty_like(gfb) if capture else dgfb  # unused pointer when CAPTURE=False

            grid = (B, (N + block_n - 1) // block_n)
            with torch.cuda.device(gf.device):
                _triton_closed_loop_spin4_bwd_kernel[grid](
                    gf, uf, pf, gfb,
                    cLi if has_init else uf,
                    cRi if has_init else pf,
                    CL, CR, dqLf, dqRf, dCLf, dCRf,
                    dgen, du, dp, dgfb, dcLi, dcRi, adjoint,
                    T, N=N, BLOCK_N=block_n, HAS_INIT=has_init, CAPTURE=capture,
                )
            if capture:
                _observe_v7(ctx.observer, "backward", adjoint=adjoint, dCL=dCLf, dCR=dCRf,
                            dqL=dqLf, dqR=dqRf, dgen=dgen, dgamma_fb=dgfb)
            return dgen, du, dp, dgfb, (dcLi if has_init else None), (dcRi if has_init else None)


def flash_closed_loop_spin4_scan(
    gen: torch.Tensor,
    u_hat: torch.Tensor,
    p_hat: torch.Tensor,
    gamma_fb: torch.Tensor,
    CL_init: torch.Tensor | None = None,
    CR_init: torch.Tensor | None = None,
    force_pytorch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """V7-Continuous Fused Closed-Loop Spin(4) Scan (Single-Launch Triton GPU + Exact PyTorch Fallback).

    Computes for t = 0..T-1:
      z_t = u_hat_t^T C_{t-1} p_hat_t  in [-1, 1]
      (qL_t, qR_t) = qexp((1 + gamma_t * z_t) * gen_t)
      C_t = (qL_t, qR_t) * C_{t-1}
    """
    if (not force_pytorch) and is_triton_prefix_enabled(gen):
        return _TritonClosedLoopSpin4Fn.apply(gen, u_hat, p_hat, gamma_fb, CL_init, CR_init)
    return _ClosedLoopSpin4TorchFn.apply(gen, u_hat, p_hat, gamma_fb, CL_init, CR_init)


def closed_loop_spin4_intervene(
    gen: torch.Tensor,
    u_hat: torch.Tensor,
    p_hat: torch.Tensor,
    gamma_fb: torch.Tensor,
    CL_init: torch.Tensor | None = None,
    CR_init: torch.Tensor | None = None,
    mode: str = "none",
    donor_CL_prev: torch.Tensor | None = None,
    donor_CR_prev: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strict SO(4)-preserving read-port causal intervention runner (inference/diagnostics).

    Modes (NEVER zeros C_{t-1} since 0 is not in SO(4)!):
      - 'none'           : true closed-loop execution (returns CL_prev, CR_prev trace too!)
      - 'zero_gamma'     : sets gamma_t = 0 on masked tokens (or all tokens if mask is None)
      - 'identity_frame' : replaces ONLY feedback read port C_{t-1}^read <- I on masked tokens
      - 'swap_frame'     : replaces ONLY feedback read port C_{t-1}^read <- donor (CL_prev, CR_prev) on masked tokens
    Always evolves the model's OWN frame C_t = R_t C_{t-1} cleanly on Spin(4)!
    """
    gf = gen.float()
    uf = u_hat.float()
    pf = p_hat.float()
    gfb = gamma_fb.float()
    B, T, N, _ = gf.shape

    if CL_init is not None and CR_init is not None:
        cL = CL_init.float() / CL_init.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
        cR = CR_init.float() / CR_init.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
    else:
        cL = gf.new_zeros(B, N, 4)
        cL[..., 0] = 1.0
        cR = gf.new_zeros(B, N, 4)
        cR[..., 0] = 1.0

    id_q = gf.new_zeros(B, N, 4)
    id_q[..., 0] = 1.0

    qL_out = gf.new_empty(B, T, N, 4)
    qR_out = gf.new_empty(B, T, N, 4)
    CL_out = gf.new_empty(B, T, N, 4)
    CR_out = gf.new_empty(B, T, N, 4)
    CL_prev_out = gf.new_empty(B, T, N, 4)
    CR_prev_out = gf.new_empty(B, T, N, 4)

    for t in range(T):
        CL_prev_out[:, t] = cL
        CR_prev_out[:, t] = cR

        if token_mask is not None:
            m_t = token_mask[:, t].view(B, 1, 1)  # (B, 1, 1) bool
            m_s = token_mask[:, t].view(B, 1)
        else:
            m_t = None
            m_s = None

        # Choose SO(4) read-port frame C_{t-1}^{read}
        if mode == "identity_frame":
            rCL = torch.where(m_t, id_q, cL) if m_t is not None else id_q
            rCR = torch.where(m_t, id_q, cR) if m_t is not None else id_q
        elif mode == "swap_frame":
            assert donor_CL_prev is not None and donor_CR_prev is not None
            dL_t = donor_CL_prev[:, t].float()
            dR_t = donor_CR_prev[:, t].float()
            rCL = torch.where(m_t, dL_t, cL) if m_t is not None else dL_t
            rCR = torch.where(m_t, dR_t, cR) if m_t is not None else dR_t
        else:
            rCL, rCR = cL, cR

        gam_t = gfb[:, t]
        if mode == "zero_gamma":
            gam_t = torch.where(m_s, torch.zeros_like(gam_t), gam_t) if m_s is not None else torch.zeros_like(gam_t)

        # w = rCL * p_hat * conj(rCR)
        uw, ux, uy, uz = uf[:, t].unbind(-1)
        pw, px, py, pz = pf[:, t].unbind(-1)
        rLw, rLx, rLy, rLz = rCL.unbind(-1)
        rRw, rRx, rRy, rRz = rCR.unbind(-1)

        hw = rLw * pw - rLx * px - rLy * py - rLz * pz
        hx = rLw * px + rLx * pw + rLy * pz - rLz * py
        hy = rLw * py - rLx * pz + rLy * pw + rLz * px
        hz = rLw * pz + rLx * py - rLy * px + rLz * pw

        ww = hw * rRw + hx * rRx + hy * rRy + hz * rRz
        wx = -hw * rRx + hx * rRw - hy * rRz + hz * rRy
        wy = -hw * rRy + hx * rRz + hy * rRw - hz * rRx
        wz = -hw * rRz - hx * rRy + hy * rRx + hz * rRw

        z_t = uw * ww + ux * wx + uy * wy + uz * wz
        s_t = 1.0 + gam_t * z_t

        vLx, vLy, vLz, vRx, vRy, vRz = gf[:, t].unbind(-1)
        qLw, qLx, qLy, qLz = _qexp_f32_stable(s_t * vLx, s_t * vLy, s_t * vLz)
        qRw, qRx, qRy, qRz = _qexp_f32_stable(s_t * vRx, s_t * vRy, s_t * vRz)

        qL_t = torch.stack([qLw, qLx, qLy, qLz], dim=-1)
        qR_t = torch.stack([qRw, qRx, qRy, qRz], dim=-1)
        qL_out[:, t] = qL_t
        qR_out[:, t] = qR_t

        # Evolve model's OWN cumulative frame C_t = norm(q_t * C_{t-1})
        pLw, pLx, pLy, pLz = cL.unbind(-1)
        pRw, pRx, pRy, pRz = cR.unbind(-1)
        nLw = qLw * pLw - qLx * pLx - qLy * pLy - qLz * pLz
        nLx = qLw * pLx + qLx * pLw + qLy * pLz - qLz * pLy
        nLy = qLw * pLy - qLx * pLz + qLy * pLw + qLz * pLx
        nLz = qLw * pLz + qLx * pLy - qLy * pLx + qLz * pLw
        cL = torch.stack([nLw, nLx, nLy, nLz], dim=-1)
        cL = cL / cL.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        nRw = qRw * pRw - qRx * pRx - qRy * pRy - qRz * pRz
        nRx = qRw * pRx + qRx * pRw + qRy * pRz - qRz * pRy
        nRy = qRw * pRy - qRx * pRz + qRy * pRw + qRz * pRx
        nRz = qRw * pRz + qRx * pRy - qRy * pRx + qRz * pRw
        cR = torch.stack([nRw, nRx, nRy, nRz], dim=-1)
        cR = cR / cR.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        CL_out[:, t] = cL
        CR_out[:, t] = cR

    return qL_out, qR_out, CL_out, CR_out, CL_prev_out, CR_prev_out

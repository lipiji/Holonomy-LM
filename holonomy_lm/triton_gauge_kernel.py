"""Flash-Holonomy: Register-Resident Fused Triton & Exact Factored PyTorch Kernels
for Multi-Block Non-Abelian O(d_k) Gauge-Memory (d_k = 4 * r, e.g. d_k = 16 = 4 x Spin(4)).

Key Algorithmic Breakthrough over V1:
  - NEVER materializes a dense (d_k x d_k) matrix A_t!
  - Complexity per token per head is strictly O(d_k * d_v) instead of O(d_k^2 * d_v * log C):
      1) Delta-Rule / Householder Erasure : H_tilde = H - beta * k @ (k^T @ H)
      2) Block-Diagonal Spin(4)^r Rotation: H_rot[b] = alpha * R[b] @ H_tilde[b]   (b = 0..r-1)
      3) Covariant Key-Value Write        : H = H_rot + gamma * k @ v^T
      4) Query Readout                    : y = q^T @ H
  - Chunk-checkpointed HBM storage: saves H ONLY once every C=32 tokens (~32x less VRAM!).
  - Exact analytical reverse-adjoint backward recomputing intra-chunk states in registers/SRAM.
  - Auto-dispatches to Fused Triton CUDA kernel on NVIDIA GPUs (with automatic fallback to exact
    PyTorch factored engine on CPU or when Triton is unavailable / disabled via HOLONOMY_NO_TRITON=1).
"""

from __future__ import annotations

import os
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
        # u = k^T @ H -> (BM, dv)
        u = torch.einsum("bk,bkv->bv", k, H)
        H_tilde = H - beta * (k.unsqueeze(-1) * u.unsqueeze(-2))
    else:
        H_tilde = H

    if R is not None:
        r = dk // 4
        # Block-diagonal Spin(4)^r rotation: (BM, r, 4, 4) @ (BM, r, 4, dv)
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

        # Save ONLY compact inputs + chunk boundary checkpoints H_ckpts (32x less VRAM than saving H_t!)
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

            # Recompute intra-chunk states chunk-by-chunk in reverse (O(C) local buffer!)
            H_buf = torch.empty(BM, C, dk, dv, device=q.device, dtype=torch.float32)

            for c in range(n_chunks - 1, -1, -1):
                t0 = c * C
                t1 = min(T, t0 + C)
                clen = t1 - t0

                # 1. Recompute intra-chunk H_{t-1} states from checkpoint H_ckpts[:, c]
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

                # 2. Reverse adjoint pass across chunk c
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

                    # (a) Readout y_t = q_t^T @ H_t
                    dq[:, t] = torch.einsum("bkv,bv->bk", H_t, dyt)
                    dH = dH + qt.unsqueeze(-1) * dyt.unsqueeze(-2)

                    # (b) Write + gamma_t * k_t @ v_t^T
                    dH_v = torch.einsum("bkv,bv->bk", dH, vt)
                    dH_k = torch.einsum("bkv,bk->bv", dH, kt)
                    dg[:, t] = (kt * dH_v).sum(dim=-1)
                    dv_g[:, t] = gt.squeeze(-1) * dH_k
                    dk_t = gt.squeeze(-1) * dH_v

                    # (c) Rotation + decay: alpha_t * R_t @ H_tilde
                    da[:, t] = (dH * pt).sum(dim=(-1, -2))
                    if ctx.use_rot:
                        dH_blk = dH.view(BM, r, 4, dv)
                        Ht_blk = H_tilde.view(BM, r, 4, dv)
                        dR[:, t] = at.unsqueeze(-1) * torch.matmul(dH_blk, Ht_blk.transpose(-1, -2))
                        dH_tilde = at * torch.matmul(Rt.transpose(-1, -2), dH_blk).view(BM, dk, dv)
                    else:
                        dH_tilde = at * dH

                    # (d) Householder / Delta-Rule erasure: H_tilde = H_prev - beta * k @ (k^T @ H_prev)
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

                # Add upstream gradient arriving at chunk boundary H_ckpts[:, c] (== H_{t0-1})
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
# 2. Fused Register-Resident Triton CUDA Forward & Backward Kernels!
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _triton_holonomy_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, BETA_ptr, G_ptr, R_ptr,
        H0_ptr, Y_ptr, HF_ptr, HCKPT_ptr,
        T,
        DK: tl.constexpr,
        DV: tl.constexpr,
        DV_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        USE_BETA: tl.constexpr,
        USE_ROT: tl.constexpr,
        HAS_INIT: tl.constexpr,
    ):
        """1 program per (batch * head) — keeps entire H (DK, DV_PAD) resident in GPU registers!"""
        pid = tl.program_id(0)
        offs_k = tl.arange(0, DK)
        offs_v = tl.arange(0, DV_PAD)
        v_mask = offs_v < DV
        kv_mask = v_mask[None, :]

        # Load initial memory state H (DK, DV_PAD) into registers ONCE
        if HAS_INIT:
            h_base = pid * DK * DV
            H = tl.load(H0_ptr + h_base + offs_k[:, None] * DV + offs_v[None, :], mask=kv_mask, other=0.0).to(tl.float32)
        else:
            H = tl.zeros((DK, DV_PAD), dtype=tl.float32)

        # Base pointers for this (batch, head)
        qk_base = pid * T * DK
        v_base = pid * T * DV
        s_base = pid * T
        r_base = pid * T * (DK // 4) * 16
        ckpt_base = pid * N_CHUNKS * DK * DV

        # Precompute block-diagonal indices for 4x4 Spin(4) rotations (DK = 4*r, compile-time unrolled)
        # Group index g = offs_k // 4, local row i = offs_k % 4
        blk_id = offs_k // 4
        local_i = offs_k % 4

        for t in range(T):
            # Save chunk checkpoint H every CHUNK tokens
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

            # 1. Rank-1 Householder / Delta-Rule Erasure: H_tilde = H - beta * k @ (k^T @ H)
            if USE_BETA:
                bt = tl.load(BETA_ptr + s_base + t).to(tl.float32)
                u = tl.sum(H * kt[:, None], axis=0)  # (DV_PAD,)
                H_tilde = H - bt * kt[:, None] * u[None, :]
            else:
                H_tilde = H

            # 2. Block-Diagonal Spin(4)^r Rotation: H_rot[4b+i] = alpha * sum_{j=0..3} R[b, i, j] * H_tilde[4b+j]
            if USE_ROT:
                # Build exact block-diagonal rotation matrix R_full (DK, DK) in registers via masked loads!
                # Row row_k = offs_k[:, None], Col col_k = offs_k[None, :]
                same_blk = (blk_id[:, None] == blk_id[None, :])
                r_off = blk_id[:, None] * 16 + local_i[:, None] * 4 + local_i[None, :]
                R_full = tl.load(R_ptr + r_base + t * (DK // 4) * 16 + r_off, mask=same_blk, other=0.0).to(tl.float32)
                H_rot = at * tl.dot(R_full, H_tilde, allow_tf32=False)
            else:
                H_rot = at * H_tilde

            # 3. Covariant Write: H = H_rot + gamma * k @ v^T
            H = H_rot + gt * kt[:, None] * vt[None, :]

            # 4. Query Readout: y_t = q_t^T @ H
            yt = tl.sum(H * qt[:, None], axis=0)
            tl.store(Y_ptr + v_base + t * DV + offs_v, yt, mask=v_mask)

        # Store final state H_T
        tl.store(HF_ptr + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :], H, mask=kv_mask)

    @triton.jit
    def _triton_holonomy_bwd_linear_kernel(
        Q_ptr, K_ptr, V_ptr, A_ptr, BETA_ptr, G_ptr, R_ptr,
        HCKPT_ptr, HBUF_ptr, DY_ptr, DHF_ptr, DHPREV_ptr,
        DQ_ptr, DK_ptr, DV_ptr, DA_ptr, DBETA_ptr, DG_ptr, DR_ptr, DH0_ptr,
        T,
        DK: tl.constexpr,
        DV: tl.constexpr,
        DV_PAD: tl.constexpr,
        CHUNK: tl.constexpr,
        N_CHUNKS: tl.constexpr,
        USE_BETA: tl.constexpr,
        USE_ROT: tl.constexpr,
        HAS_INIT: tl.constexpr,
        HAS_DHF: tl.constexpr,
        HAS_DHPREV: tl.constexpr,
    ):
        """Strictly O(T) exact reverse-adjoint Triton backward kernel using O(CHUNK) per-head L2-cached scratch."""
        pid = tl.program_id(0)
        offs_k = tl.arange(0, DK)
        offs_v = tl.arange(0, DV_PAD)
        v_mask = offs_v < DV
        kv_mask = v_mask[None, :]

        blk_id = offs_k // 4
        local_i = offs_k % 4
        same_blk = (blk_id[:, None] == blk_id[None, :])
        r_off = blk_id[:, None] * 16 + local_i[:, None] * 4 + local_i[None, :]

        qk_base = pid * T * DK
        v_base = pid * T * DV
        s_base = pid * T
        r_base = pid * T * (DK // 4) * 16
        ckpt_base = pid * N_CHUNKS * DK * DV
        buf_base = pid * CHUNK * DK * DV

        if HAS_DHF:
            dH = tl.load(DHF_ptr + pid * DK * DV + offs_k[:, None] * DV + offs_v[None, :], mask=kv_mask, other=0.0).to(tl.float32)
        else:
            dH = tl.zeros((DK, DV_PAD), dtype=tl.float32)

        for rev_c in range(N_CHUNKS):
            c = N_CHUNKS - 1 - rev_c
            t0 = c * CHUNK
            t1 = tl.minimum(T, t0 + CHUNK)
            clen = t1 - t0

            # 1. Forward replay within chunk c (saves H_{t-1} in tiny L2-resident scratch HBUF)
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
                    if USE_ROT:
                        R_full = tl.load(R_ptr + r_base + t * (DK // 4) * 16 + r_off, mask=same_blk, other=0.0).to(tl.float32)
                        H_cur = at * tl.dot(R_full, Ht, allow_tf32=False) + gt * kt[:, None] * vt[None, :]
                    else:
                        H_cur = at * Ht + gt * kt[:, None] * vt[None, :]

            # 2. Reverse adjoint pass across chunk c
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

                    if USE_ROT:
                        R_full = tl.load(R_ptr + r_base + t * (DK // 4) * 16 + r_off, mask=same_blk, other=0.0).to(tl.float32)
                        pt = tl.dot(R_full, H_tilde, allow_tf32=False)
                    else:
                        R_full = tl.zeros((DK, DK), dtype=tl.float32)
                        pt = H_tilde

                    H_t = at * pt + gt * kt[:, None] * vt[None, :]

                    # (a) Readout y_t = q_t^T @ H_t
                    dqt = tl.sum(H_t * dyt[None, :], axis=1)
                    tl.store(DQ_ptr + qk_base + t * DK + offs_k, dqt)
                    dH = dH + qt[:, None] * dyt[None, :]

                    # (b) Write + gamma_t * k_t @ v_t^T
                    dH_v = tl.sum(dH * vt[None, :], axis=1)
                    dH_k = tl.sum(dH * kt[:, None], axis=0)
                    dgt = tl.sum(kt * dH_v, axis=0)
                    tl.store(DG_ptr + s_base + t, dgt)
                    tl.store(DV_ptr + v_base + t * DV + offs_v, gt * dH_k, mask=v_mask)
                    dk_t = gt * dH_v

                    # (c) Rotation + decay
                    dat = tl.sum(tl.sum(dH * pt, axis=1), axis=0)
                    tl.store(DA_ptr + s_base + t, dat)
                    if USE_ROT:
                        dR_full = at * tl.dot(dH, tl.trans(H_tilde), allow_tf32=False)
                        tl.store(DR_ptr + r_base + t * (DK // 4) * 16 + r_off, dR_full, mask=same_blk)
                        dH_tilde = at * tl.dot(tl.trans(R_full), dH, allow_tf32=False)
                    else:
                        dH_tilde = at * dH

                    # (d) Erasure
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


    class _TritonHolonomyScanFn(torch.autograd.Function):
        """Fused Triton CUDA forward & exact linear-time reverse-adjoint backward."""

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
            use_rot = R is not None
            has_init = H_init is not None

            qf = q.permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            kf = k.permute(0, 2, 1, 3).reshape(BM, T, dk).contiguous()
            vf = v.permute(0, 2, 1, 3).reshape(BM, T, dv).contiguous()
            af = alpha.permute(0, 2, 1).reshape(BM, T).contiguous()
            gf = gamma.permute(0, 2, 1).reshape(BM, T).contiguous()
            bf = beta.permute(0, 2, 1).reshape(BM, T).contiguous() if use_beta else af
            Rf = R.permute(0, 2, 1, 3, 4, 5).reshape(BM, T, r, 4, 4).contiguous() if use_rot else qf
            H0f = H_init.reshape(BM, dk, dv).contiguous() if has_init else qf

            Y = torch.empty(BM, T, dv, device=q.device, dtype=torch.float32)
            H_final = torch.empty(BM, dk, dv, device=q.device, dtype=torch.float32)
            H_ckpts = torch.empty(BM, n_chunks, dk, dv, device=q.device, dtype=torch.float32)

            _triton_holonomy_fwd_kernel[(BM,)](
                qf, kf, vf, af, bf, gf, Rf, H0f, Y, H_final, H_ckpts,
                T,
                DK=dk, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                USE_BETA=use_beta, USE_ROT=use_rot, HAS_INIT=has_init,
            )

            H_ckpts_save = H_ckpts.to(orig_dtype)
            ctx.save_for_backward(
                qf, kf, vf, af,
                bf if use_beta else q.new_empty(0),
                gf,
                Rf if use_rot else q.new_empty(0),
                H_ckpts_save,
            )
            ctx.meta = (B, T, m, dk, dv, dv_pad, C, n_chunks, use_beta, use_rot, has_init, orig_dtype)

            Y_out = Y.reshape(B, m, T, dv).permute(0, 2, 1, 3).to(orig_dtype)
            H_final_out = H_final.reshape(B, m, dk, dv).to(orig_dtype)
            H_prev_out = H_ckpts_save.reshape(B, m, n_chunks, dk, dv).permute(0, 2, 1, 3, 4)
            return Y_out, H_final_out, H_prev_out

        @staticmethod
        def backward(ctx, dY_out, dH_final, dH_prev):
            qf, kf, vf, af, bf, gf, Rf, H_ckpts_s = ctx.saved_tensors
            B, T, m, dk, dv, dv_pad, C, n_chunks, use_beta, use_rot, has_init, orig_dtype = ctx.meta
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
            dR = torch.empty(BM, T, r, 4, 4, device=qf.device, dtype=torch.float32) if use_rot else dq
            dH0 = torch.empty(BM, dk, dv, device=qf.device, dtype=torch.float32) if has_init else dq
            H_buf = torch.empty(BM, C, dk, dv, device=qf.device, dtype=torch.float32)

            _triton_holonomy_bwd_linear_kernel[(BM,)](
                qf, kf, vf, af, bf if use_beta else af, gf, Rf if use_rot else qf,
                H_ckpts_s.contiguous(), H_buf, dYf, dHFf, dHPf,
                dq, dk_g, dv_g, da, db, dg, dR, dH0,
                T,
                DK=dk, DV=dv, DV_PAD=dv_pad, CHUNK=C, N_CHUNKS=n_chunks,
                USE_BETA=use_beta, USE_ROT=use_rot, HAS_INIT=has_init,
                HAS_DHF=has_dhf, HAS_DHPREV=has_dhp,
            )

            dq_out = dq.reshape(B, m, T, dk).permute(0, 2, 1, 3).to(orig_dtype)
            dk_out = dk_g.reshape(B, m, T, dk).permute(0, 2, 1, 3).to(orig_dtype)
            dv_out = dv_g.reshape(B, m, T, dv).permute(0, 2, 1, 3).to(orig_dtype)
            da_out = da.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype)
            db_out = db.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype) if use_beta else None
            dg_out = dg.reshape(B, m, T).permute(0, 2, 1).to(orig_dtype)
            dR_out = dR.reshape(B, m, T, r, 4, 4).permute(0, 2, 1, 3, 4, 5).to(orig_dtype) if use_rot else None
            dH0_out = dH0.reshape(B, m, dk, dv).to(orig_dtype) if has_init else None
            return dq_out, dk_out, dv_out, da_out, db_out, dg_out, dR_out, dH0_out, None


def is_triton_enabled(tensor: torch.Tensor, dk: int) -> bool:
    """Use fused Triton kernel on CUDA when Triton is installed and dk is a power-of-2 >= 16."""
    if not _HAS_TRITON or not tensor.is_cuda:
        return False
    if os.environ.get("HOLONOMY_NO_TRITON", "0") == "1":
        return False
    # tl.dot requires M, K >= 16 on NVIDIA Tensor Cores!
    return dk >= 16 and (dk & (dk - 1)) == 0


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
    """Unified entry point: dispatches to Register-Resident Triton CUDA kernel when available,
    else exact factored PyTorch chunk-checkpointed adjoint engine.
    """
    dk = q.shape[-1]
    if (not force_pytorch) and is_triton_enabled(q, dk):
        return _TritonHolonomyScanFn.apply(q, k, v, alpha, beta, gamma, R, H_init, chunk_size)
    return _FactoredHolonomyTorchFn.apply(q, k, v, alpha, beta, gamma, R, H_init, chunk_size)

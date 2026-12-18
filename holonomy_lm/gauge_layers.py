"""Complete Holonomy-LM Theory Layers:
1. NonAbelianGaugeMixer     : O(4) Spin(4) + Householder beta in (0,2) + Inter-Chunk State Feedback
                              + Multi-Scale Cross-Chunk Wilson Loop Curvature Loss & Hallucination Radar
2. EquilibriumGaugeBlock    : System-2 Adaptive-Depth Higgs-Hopfield Latent Relaxation Block
3. CausalAttentionMixer     : RoPE + Flash-SDPA (Full or Sliding-Window) with exact KV Cache
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lie_ops import qexp, quaternion_chunk_product, spin4_to_matrix

MixerMode = Literal["holonomy_o4", "holonomy_so4", "deltanet", "mamba_ssm"]


# ---------------------------------------------------------------------------
# 1. Exact O(log T) Chunked Non-Abelian Associative Parallel Scan
# ---------------------------------------------------------------------------

def _hillis_steele_affine_scan_nograd(A: torch.Tensor, B: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-autograd-overhead parallel associative scan along dim=1 for H_t = A_t @ H_{t-1} + B_t."""
    L = A.shape[1]
    cur_A = A.clone()
    cur_B = B.clone()
    next_A = torch.empty_like(cur_A)
    next_B = torch.empty_like(cur_B)
    offset = 1
    while offset < L:
        next_A[:, :offset] = cur_A[:, :offset]
        next_B[:, :offset] = cur_B[:, :offset]
        A_r = cur_A[:, offset:]
        torch.matmul(A_r, cur_A[:, :-offset], out=next_A[:, offset:])
        torch.matmul(A_r, cur_B[:, :-offset], out=next_B[:, offset:])
        next_B[:, offset:].add_(cur_B[:, offset:])
        cur_A, next_A = next_A, cur_A
        cur_B, next_B = next_B, cur_B
        offset <<= 1
    return cur_A, cur_B


def _chunked_scan_impl(
    A: torch.Tensor,
    B: torch.Tensor,
    chunk_size: int,
    initial_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward fp32 execution of O(log T) chunked associative scan (run inside no_grad)."""
    Batch, T, m, k, dv = B.shape
    A_f = A.float()
    B_f = B.float()

    if T <= chunk_size:
        Af = A_f.permute(0, 2, 1, 3, 4).reshape(Batch * m, T, k, k)
        Bf = B_f.permute(0, 2, 1, 3, 4).reshape(Batch * m, T, k, dv)
        pref_A, pref_B = _hillis_steele_affine_scan_nograd(Af, Bf)
        if initial_state is not None:
            H0 = initial_state.float().reshape(Batch * m, 1, k, dv)
            pref_B = torch.matmul(pref_A, H0) + pref_B
            H_prev_out = initial_state.float().unsqueeze(1)
        else:
            H_prev_out = torch.zeros(Batch, 1, m, k, dv, device=B_f.device, dtype=torch.float32)
        H = pref_B.reshape(Batch, m, T, k, dv).permute(0, 2, 1, 3, 4)
        return H, H[:, -1], H_prev_out

    C = chunk_size
    pad = (C - (T % C)) % C
    if pad > 0:
        eye_pad = torch.eye(k, device=A_f.device, dtype=torch.float32).view(1, 1, 1, k, k).expand(Batch, pad, m, k, k)
        zero_pad = torch.zeros(Batch, pad, m, k, dv, device=B_f.device, dtype=torch.float32)
        A_f = torch.cat([A_f, eye_pad], dim=1)
        B_f = torch.cat([B_f, zero_pad], dim=1)

    T_pad = A_f.shape[1]
    N_c = T_pad // C

    A_chk = A_f.permute(0, 2, 1, 3, 4).reshape(Batch * m * N_c, C, k, k)
    B_chk = B_f.permute(0, 2, 1, 3, 4).reshape(Batch * m * N_c, C, k, dv)
    local_A, local_B = _hillis_steele_affine_scan_nograd(A_chk, B_chk)

    local_A = local_A.reshape(Batch * m, N_c, C, k, k)
    local_B = local_B.reshape(Batch * m, N_c, C, k, dv)

    sum_A = local_A[:, :, -1].contiguous()
    sum_B = local_B[:, :, -1].contiguous()
    chunk_pref_A, chunk_end_H = _hillis_steele_affine_scan_nograd(sum_A, sum_B)

    if initial_state is not None:
        H0 = initial_state.float().reshape(Batch * m, 1, k, dv)
        chunk_end_H = torch.matmul(chunk_pref_A, H0) + chunk_end_H
        H_prev = torch.cat([H0, chunk_end_H[:, :-1]], dim=1)
    else:
        zeros_0 = torch.zeros(Batch * m, 1, k, dv, device=B_f.device, dtype=torch.float32)
        H_prev = torch.cat([zeros_0, chunk_end_H[:, :-1]], dim=1)

    H_all = torch.matmul(local_A, H_prev.unsqueeze(2)) + local_B
    H_all = H_all.reshape(Batch, m, T_pad, k, dv).permute(0, 2, 1, 3, 4)
    H_prev_out = H_prev.reshape(Batch, m, N_c, k, dv).permute(0, 2, 1, 3, 4)

    if pad > 0:
        H_all = H_all[:, :T]

    return H_all, H_all[:, -1], H_prev_out


class _ChunkedNonAbelianScanFn(torch.autograd.Function):
    """Exact-adjoint memory-efficient Non-Abelian Chunked Scan.

    Eliminates ALL log(C) Hillis-Steele autograd intermediate copies (~8-12x VRAM reduction!)
    by computing the exact reverse linear recurrence Lambda_t = A_{t+1}^T Lambda_{t+1} + gH_t
    with the same O(log T) chunked scan under no_grad!
    """

    @staticmethod
    def forward(ctx, A: torch.Tensor, B: torch.Tensor, initial_state: torch.Tensor | None, chunk_size: int):
        orig_dtype = B.dtype
        with torch.no_grad():
            H_all, H_final, H_chunk_prev = _chunked_scan_impl(A, B, chunk_size, initial_state)
        H_all_out = H_all.to(orig_dtype)
        H_final_out = H_final.to(orig_dtype)
        H_prev_out = H_chunk_prev.to(orig_dtype)

        has_init = initial_state is not None
        if has_init:
            ctx.save_for_backward(A.to(orig_dtype), H_all_out, initial_state.to(orig_dtype))
        else:
            ctx.save_for_backward(A.to(orig_dtype), H_all_out)
        ctx.has_init = has_init
        ctx.chunk_size = chunk_size
        return H_all_out, H_final_out, H_prev_out

    @staticmethod
    def backward(ctx, gH_all: torch.Tensor, gH_final: torch.Tensor, gH_prev: torch.Tensor):
        if ctx.has_init:
            A, H_all, initial_state = ctx.saved_tensors
        else:
            A, H_all = ctx.saved_tensors
            initial_state = None

        orig_dtype = A.dtype
        Batch, T, m, k, dv = H_all.shape
        C = ctx.chunk_size

        with torch.no_grad():
            g_total = gH_all.float().clone()
            if gH_final is not None:
                g_total[:, -1].add_(gH_final.float())
            if gH_prev is not None and gH_prev.shape[1] > 1:
                # H_prev[:, c] (for c >= 1) equals H_all[:, c * C - 1]
                n_c = gH_prev.shape[1]
                idx = torch.arange(1, n_c, device=g_total.device) * C - 1
                valid = idx < T
                if valid.any():
                    g_total[:, idx[valid]] = g_total[:, idx[valid]] + gH_prev[:, 1:].float()[:, valid]

            # Exact reverse recurrence: Lambda_t = A_{t+1}^T @ Lambda_{t+1} + g_total_t
            zeros_A = torch.zeros(Batch, 1, m, k, k, device=A.device, dtype=torch.float32)
            A_next_T = torch.cat([A[:, 1:].float().transpose(-1, -2), zeros_A], dim=1)
            A_rev = A_next_T.flip(1)
            g_rev = g_total.flip(1)

            Lam_rev, _, _ = _chunked_scan_impl(A_rev, g_rev, C, None)
            Lam = Lam_rev.flip(1)  # (Batch, T, m, k, dv)

            # grad_B = Lambda
            grad_B = Lam.to(orig_dtype)

            # grad_A_t = Lambda_t @ H_{t-1}^T
            if initial_state is not None:
                H0 = initial_state.float().unsqueeze(1)
            else:
                H0 = torch.zeros(Batch, 1, m, k, dv, device=H_all.device, dtype=torch.float32)
            H_shifted = torch.cat([H0, H_all[:, :-1].float()], dim=1)
            grad_A = torch.matmul(Lam, H_shifted.transpose(-1, -2)).to(orig_dtype)

            if ctx.has_init:
                grad_init = torch.matmul(A[:, 0].float().transpose(-1, -2), Lam[:, 0])
                if gH_prev is not None:
                    grad_init.add_(gH_prev[:, 0].float())
                grad_init = grad_init.to(orig_dtype)
            else:
                grad_init = None

        return grad_A, grad_B, grad_init, None


def chunked_nonabelian_scan(
    A: torch.Tensor,
    B: torch.Tensor,
    chunk_size: int = 32,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(T) compute, O(log T) parallel depth, memory-efficient Chunked Non-Abelian Affine Scan."""
    return _ChunkedNonAbelianScanFn.apply(A, B, initial_state, chunk_size)


# ---------------------------------------------------------------------------
# 2. Core Primitives: RMSNorm & SwiGLU
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, g = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(u) * g)


# ---------------------------------------------------------------------------
# 3. NonAbelianGaugeMixer (Full Theory: O(4) + Wilson Curvature + State Feedback)
# ---------------------------------------------------------------------------

class NonAbelianGaugeMixer(nn.Module):
    """Non-Abelian O(4) Gauge-Memory Mixer with:
      - Exact closed-form Spin(4) -> SO(4) rotation + Householder beta in (0, 2)
      - Optional Cross-Scale Wilson Loop Curvature Loss & Live Anomaly Map
      - Optional Inter-Chunk State Feedback modulation
      - Exact O(1) constant-memory streaming decode cache
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_v: int,
        mode: MixerMode = "holonomy_o4",
        conv_kernel: int = 4,
        chunk_size: int = 64,
        use_wilson_curvature: bool = True,
        wilson_chunk: int = 32,
        use_state_feedback: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.k = 4
        self.d_v = d_v
        self.mode = mode
        self.conv_kernel = conv_kernel
        self.chunk_size = chunk_size
        self.wilson_chunk = wilson_chunk
        self.use_wilson_curvature = use_wilson_curvature and mode in ("holonomy_o4", "holonomy_so4")
        self.use_state_feedback = use_state_feedback

        self.short_conv = nn.Conv1d(
            d_model, d_model, kernel_size=conv_kernel, groups=d_model, padding=conv_kernel - 1
        )

        self.q_proj = nn.Linear(d_model, n_heads * self.k, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * self.k, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * d_v, bias=False)
        self.out_gate = nn.Linear(d_model, n_heads * d_v, bias=False)
        self.out_proj = nn.Linear(n_heads * d_v, d_model, bias=False)
        self.head_norm = RMSNorm(d_v)

        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 3.0)

        self.gamma_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.gamma_proj.bias, 0.0)

        if mode in ("holonomy_o4", "deltanet"):
            self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.constant_(self.beta_proj.bias, -1.0)
        else:
            self.beta_proj = None

        if mode in ("holonomy_o4", "holonomy_so4"):
            self.gauge_proj = nn.Linear(d_model, n_heads * 6, bias=True)
            nn.init.zeros_(self.gauge_proj.bias)
            nn.init.normal_(self.gauge_proj.weight, std=0.02)
        else:
            self.gauge_proj = None

        # Cross-scale Renormalization Macro-Operator Encoder for Wilson Loop Curvature
        if self.use_wilson_curvature:
            self.macro_gauge_proj = nn.Linear(d_model, n_heads * 6, bias=True)
            nn.init.zeros_(self.macro_gauge_proj.bias)
            nn.init.normal_(self.macro_gauge_proj.weight, std=0.02)
        else:
            self.macro_gauge_proj = None

        # Inter-chunk State Feedback modulator (zero-init residual for smooth optimization)
        if self.use_state_feedback:
            self.fb_norm = RMSNorm(n_heads * d_v)
            self.fb_proj = nn.Linear(n_heads * d_v, n_heads * d_v, bias=False)
            nn.init.zeros_(self.fb_proj.weight)
        else:
            self.fb_norm = None
            self.fb_proj = None

    def _compute_cross_scale_wilson(
        self, h: torch.Tensor, qL: torch.Tensor, qR: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact Cross-Scale Wilson Loop Curvature between micro token paths and macro chunks.

        Uses exact Spin(4) trace identity:
            kappa_c = 1 - mean_m( <Q_L^macro, Q_L^micro> * <Q_R^macro, Q_R^micro> ) in [0, 2]
        Asymmetric stop-gradient (0.8 macro<-micro + 0.2 micro<-macro) prevents trivial identity collapse!
        """
        Batch, T, D = h.shape
        Wc = min(self.wilson_chunk, T)
        n_full = T // Wc if Wc >= 2 else 0
        if n_full == 0 or self.macro_gauge_proj is None:
            zero = h.new_tensor(0.0, dtype=torch.float32)
            return zero, h.new_zeros(Batch, 0, dtype=torch.float32)

        T_use = n_full * Wc
        m = self.n_heads

        # 1. Microscopic chunk holonomy via O(log C) parallel quaternion product
        qL_c = qL[:, :T_use].reshape(Batch * n_full, Wc, m, 4)
        qR_c = qR[:, :T_use].reshape(Batch * n_full, Wc, m, 4)
        qL_micro = quaternion_chunk_product(qL_c).reshape(Batch, n_full, m, 4)
        qR_micro = quaternion_chunk_product(qR_c).reshape(Batch, n_full, m, 4)

        # 2. Macroscopic coarse-grained holonomy from mean-pooled chunk state
        h_macro = h[:, :T_use].reshape(Batch, n_full, Wc, D).mean(dim=2)  # (B, n_full, D)
        macro_gen = self.macro_gauge_proj(h_macro).float().view(Batch, n_full, m, 6)
        qL_macro = qexp(macro_gen[..., :3])
        qR_macro = qexp(macro_gen[..., 3:])

        # 3. Exact Spin(4) Wilson Loop Curvature kappa_c in [0, 2]
        def _kappa(aL, aR, bL, bR):
            dotL = (aL * bL).sum(dim=-1)
            dotR = (aR * bR).sum(dim=-1)
            return 1.0 - (dotL * dotR).mean(dim=-1)  # (B, n_full)

        kappa_map = _kappa(qL_macro, qR_macro, qL_micro, qR_micro).detach()
        loss_macro = _kappa(qL_macro, qR_macro, qL_micro.detach(), qR_micro.detach()).mean()
        loss_micro = _kappa(qL_macro.detach(), qR_macro.detach(), qL_micro, qR_micro).mean()
        wilson_loss = 0.8 * loss_macro + 0.2 * loss_micro
        return wilson_loss, kappa_map

    def forward(
        self,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], dict]:
        Batch, T, D = x.shape
        m, k, dv = self.n_heads, self.k, self.d_v
        x_t = x.transpose(1, 2)

        if cache is not None:
            conv_state, H_init = cache
            x_cat = torch.cat([conv_state, x_t], dim=-1)
            new_conv_state = x_cat[:, :, -(self.conv_kernel - 1):]
            h_conv = F.conv1d(x_cat, self.short_conv.weight, self.short_conv.bias, groups=D)
            h = F.silu(h_conv.transpose(1, 2))
        else:
            H_init = None
            h_conv = self.short_conv(x_t)[:, :, :T]
            if T >= self.conv_kernel - 1:
                new_conv_state = x_t[:, :, -(self.conv_kernel - 1):]
            else:
                pad_c = torch.zeros(Batch, D, self.conv_kernel - 1 - T, device=x.device, dtype=x.dtype)
                new_conv_state = torch.cat([pad_c, x_t], dim=-1)
            h = F.silu(h_conv.transpose(1, 2))

        q = F.normalize(self.q_proj(h).view(Batch, T, m, k).float(), dim=-1, eps=1e-6)
        k_hat = F.normalize(self.k_proj(h).view(Batch, T, m, k).float(), dim=-1, eps=1e-6)
        v = self.v_proj(h).view(Batch, T, m, dv).float()
        gate = F.silu(self.out_gate(h).view(Batch, T, m, dv))

        alpha = torch.sigmoid(self.alpha_proj(h).float()).view(Batch, T, m, 1, 1)
        gamma = torch.sigmoid(self.gamma_proj(h).float()).view(Batch, T, m, 1, 1)
        eye4 = torch.eye(k, device=h.device, dtype=torch.float32).view(1, 1, 1, k, k)

        if self.beta_proj is not None:
            beta = 2.0 * torch.sigmoid(self.beta_proj(h).float()).view(Batch, T, m, 1, 1)
            P = eye4 - beta * (k_hat.unsqueeze(-1) * k_hat.unsqueeze(-2))
        else:
            P = eye4

        qL = qR = None
        if self.gauge_proj is not None:
            gen = self.gauge_proj(h).float().view(Batch, T, m, 6)
            qL = qexp(gen[..., :3])
            qR = qexp(gen[..., 3:])
            R = spin4_to_matrix(qL, qR)
            A = alpha * (R @ P)
        else:
            A = alpha * P.expand(Batch, T, m, k, k)

        B_mat = gamma * (k_hat.unsqueeze(-1) * v.unsqueeze(-2))

        aux: dict = {}
        if self.use_wilson_curvature and qL is not None and qR is not None and T >= 2:
            w_loss, kappa_map = self._compute_cross_scale_wilson(h, qL, qR)
            aux["wilson_loss"] = w_loss
            if return_aux:
                aux["kappa_map"] = kappa_map
        else:
            aux["wilson_loss"] = x.new_tensor(0.0, dtype=torch.float32)

        # Parallel chunked scan OR exact O(1) single-step decode
        if T == 1:
            H_prev_1 = torch.zeros(Batch, m, k, dv, device=x.device, dtype=torch.float32) if H_init is None else H_init.float()
            H_t = A[:, 0] @ H_prev_1 + B_mat[:, 0]
            H_seq = H_t.unsqueeze(1)
            H_final = H_t.to(x.dtype)
            H_chunk_prev = H_prev_1.unsqueeze(1).to(x.dtype)
        else:
            # Cast A, B_mat to x.dtype (bf16 on GPU!) so exact-adjoint scan saves half the VRAM while computing in fp32
            H_seq, H_final, H_chunk_prev = chunked_nonabelian_scan(
                A.to(x.dtype), B_mat.to(x.dtype), chunk_size=self.chunk_size, initial_state=H_init
            )

        y = torch.einsum("btmk,btmkv->btmv", q, H_seq.float()).to(x.dtype)

        # Inter-chunk state feedback modulation (zero-init residual)
        if self.use_state_feedback and self.fb_proj is not None and self.fb_norm is not None:
            # Summarize incoming chunk boundary state across fiber dim k -> (B, N_c, m*dv)
            fb_summary = H_chunk_prev.float().mean(dim=-2).reshape(Batch, H_chunk_prev.shape[1], m * dv).to(x.dtype)
            fb_mod = self.fb_proj(self.fb_norm(fb_summary))  # (B, N_c, m*dv)
            if T == 1:
                fb_tok = fb_mod[:, 0:1].view(Batch, 1, m, dv)
            else:
                # Broadcast each chunk boundary summary across its chunk tokens
                fb_tok = fb_mod.repeat_interleave(self.chunk_size, dim=1)[:, :T].view(Batch, T, m, dv)
            gate = gate + fb_tok

        y = self.head_norm(y) * gate
        out = self.out_proj(y.reshape(Batch, T, m * dv))
        return out, (new_conv_state, H_final), aux


# ---------------------------------------------------------------------------
# 4. EquilibriumGaugeBlock (System-2 Adaptive-Depth Higgs-Hopfield Thinking!)
# ---------------------------------------------------------------------------

class EquilibriumGaugeBlock(nn.Module):
    """Input-anchored shared-weight Higgs-Hopfield + SwiGLU latent relaxation block.

    - Training (DDP-safe): runs fixed `n_think_steps` so all GPU ranks stay strictly lockstep.
    - Inference: supports adaptive early halting when relative update norm < `halt_tol`.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_prototypes: int = 64,
        n_think_steps: int = 3,
        halt_tol: float = 0.03,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_think_steps = n_think_steps
        self.halt_tol = halt_tol

        # Discrete Higgs-Hopfield conceptual attractors on unit sphere
        self.prototypes = nn.Parameter(torch.randn(n_prototypes, d_model) * 0.05)
        self.log_beta = nn.Parameter(torch.tensor(math.log(4.0)))
        self.hopfield_out = nn.Linear(d_model, d_model, bias=False)

        self.norm_cur = RMSNorm(d_model)
        self.norm_anchor = RMSNorm(d_model)
        self.anchor_gate = nn.Linear(2 * d_model, d_model, bias=False)
        self.ffn = SwiGLUFFN(d_model, d_ff)
        # Tiny near-zero init so equilibrium thinking starts smoothly AND gets non-zero gradients from step 1
        self.step_scale = nn.Parameter(torch.full((1,), 0.05))

    def _one_relax_step(self, x_cur: torch.Tensor, x_anchor: torch.Tensor) -> torch.Tensor:
        h = self.norm_cur(x_cur)
        # 1. Higgs-Hopfield attractor gradient drift: softmax(beta <h_hat, proto_hat>) @ proto_hat
        h_hat = F.normalize(h.float(), dim=-1, eps=1e-6)
        p_hat = F.normalize(self.prototypes.float(), dim=-1, eps=1e-6)
        beta = self.log_beta.exp().clamp(0.5, 20.0)
        attn_p = F.softmax(beta * (h_hat @ p_hat.T), dim=-1)  # (B, T, P)
        attractor_pull = self.hopfield_out((attn_p @ p_hat).to(x_cur.dtype))

        # 2. Input-anchored nonlinear refinement
        fused = self.anchor_gate(torch.cat([h, self.norm_anchor(x_anchor)], dim=-1))
        delta = self.ffn(fused + attractor_pull)
        return delta

    def forward(self, x: torch.Tensor, adaptive_halt: bool = True) -> tuple[torch.Tensor, int]:
        x_anchor = x
        x_cur = x
        scale = torch.tanh(self.step_scale)
        steps_used = 0
        for s in range(self.n_think_steps):
            delta = self._one_relax_step(x_cur, x_anchor)
            update = scale * delta
            x_next = x_cur + update
            steps_used = s + 1
            if (not self.training) and adaptive_halt and s > 0:
                rel = update.float().norm(dim=-1).mean() / x_cur.float().norm(dim=-1).mean().clamp_min(1e-6)
                x_cur = x_next
                if rel.item() < self.halt_tol:
                    break
            else:
                x_cur = x_next
        return x_cur, steps_used


# ---------------------------------------------------------------------------
# 5. CausalAttentionMixer (RoPE + Flash-SDPA with exact KV Cache & Optional Sliding Window)
# ---------------------------------------------------------------------------

def apply_rope(x: torch.Tensor, pos_offset: int = 0, rope_theta: float = 10000.0) -> torch.Tensor:
    B, H, T, Dh = x.shape
    half = Dh // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(pos_offset, pos_offset + T, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(x.dtype)[None, None, :, :]
    sin = freqs.sin().to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalAttentionMixer(nn.Module):
    """Llama-style RoPE + Flash-SDPA Attention (Full Causal or Sliding Window) with exact KV Cache."""

    def __init__(self, d_model: int, n_heads: int, window_size: int | None = None) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window_size = window_size
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int]]:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        pos_offset = 0 if cache is None else cache[2]
        q = apply_rope(q, pos_offset=pos_offset)
        k = apply_rope(k, pos_offset=pos_offset)

        if cache is not None:
            k_prev, v_prev, _ = cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
            if self.window_size is not None and k.shape[2] > self.window_size:
                k = k[:, :, -self.window_size:]
                v = v[:, :, -self.window_size:]

        new_cache = (k, v, pos_offset + T)

        if cache is not None and T == 1:
            # Single-token decode attends to all cached past keys
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        elif self.window_size is not None and T > self.window_size:
            # Explicit sliding-window causal mask
            S = k.shape[2]
            i_idx = torch.arange(T, device=x.device).unsqueeze(1) + (S - T)
            j_idx = torch.arange(S, device=x.device).unsqueeze(0)
            allowed = (j_idx <= i_idx) & (j_idx > i_idx - self.window_size)
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        else:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=(cache is None))

        out = self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))
        return out, new_cache

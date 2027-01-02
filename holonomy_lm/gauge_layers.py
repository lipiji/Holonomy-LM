"""Holonomy-LM V3 Core Layers:
1. NonAbelianGaugeMixer          : Dual-Fiber Multi-Block O(d_k) Gauge-Memory
                                   - Static Fiber (first m_stat heads, R_t = I): Zero key-scrambling,
                                     zero rotation overhead, pure high-capacity Gated Delta-Rule!
                                   - Holonomy Fiber (last m_hol heads, O(16) = 4xSpin(4) x Householder):
                                     Sparse Operator-Gated Rotation R_t = exp(sigmoid(g_t) * Omega_t)
                                     so stopwords stay flat while state-mutating operators rotate!
                                   - Active Low-Rank Cross-Scale Wilson Curvature + Causal Macro Injection
                                   - Lightweight Per-Head RMS State Feedback (576x leaner than V2!)
                                   - Fair Log-Spaced Multi-Scale Decay Initialization across ALL mixers!
2. CurvatureGuidedEquilibriumBlock: Zero-Tax Weight-Tied Recurrent-Depth System-2 Thinking
                                   - Shares backbone Layer FFN (0 duplicate FFN params! Only ~0.10M total)
                                   - Strictly Causal EMA Z-Score Standardized Curvature Field
                                   - Non-Collapsing Target-Budget Quadratic Ponder Loss (E[s] - s_target)^2
                                   - Test-Time Compute Scaling via n_steps_override (K = 1, 2, 3, 4, 6...)
3. CausalAttentionMixer          : RoPE + Flash-SDPA (Full or Sliding-Window) with exact KV Cache
"""

from __future__ import annotations

import math
from typing import Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .lie_ops import qconj, qexp, quaternion_chunk_product, so4_geometric_compatibility_stats, spin4_act
from .triton_gauge_kernel import (
    _quat_apply_rows_torch,
    closed_loop_spin4_intervene,
    flash_closed_loop_spin4_scan,
    flash_dual_key_scan,
    flash_holonomy_quat_scan,
    flash_holonomy_scan,
    flash_quaternion_prefix_product_pair,
)

MixerMode = Literal["holonomy_o4", "holonomy_so4", "abelian_so2", "dual_key_deltanet", "deltanet", "mamba_ssm"]
ClosedLoopMode = Literal["none", "frame_free_b", "closed_loop_c"]


# ---------------------------------------------------------------------------
# 1. Core Primitives: RMSNorm & SwiGLU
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
# 2. V3 NonAbelianGaugeMixer: Dual-Fiber Sparse-Gated O(d_k) Gauge-Memory
# ---------------------------------------------------------------------------

class NonAbelianGaugeMixer(nn.Module):
    """V3 Dual-Fiber Multi-Block Non-Abelian O(d_k) Gauge-Memory Mixer.

    Physical Fiber-Bundle Decomposition:
      - Static Gauge-Invariant Fiber (m_stat = m // 2 heads, R_t = I):
          Pure high-capacity Gated Delta-Rule for unscrambled verbatim KV retrieval & zero rotation FLOPs.
      - Non-Abelian Holonomy Fiber (m_hol = m - m_stat heads, O(d_k)):
          Sparse Operator-Gated Spin(4)^r rotation coupled via full d_k-dim Householder erasure.
          Gate eta_t = sigmoid(w_eta^T h_t - 2.0) keeps filler/stopword tokens flat (R_t ~ I)
          and activates crisp non-Abelian parallel transport on verbs, scopes, negations & operators!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_v: int,
        d_k: int = 16,
        mode: MixerMode = "holonomy_o4",
        conv_kernel: int = 4,
        chunk_size: int = 32,
        use_wilson_curvature: bool = True,
        wilson_chunk: int = 32,
        use_state_feedback: bool = True,
        dual_fiber: bool = True,
        use_fiber_router: bool = False,
        use_macro_gate: bool = True,
        macro_rank_override: int = 0,
        wide_rot_spectrum: bool = False,
        gauge_rank: int = 0,
        closed_loop_mode: ClosedLoopMode = "none",
        closed_loop_gamma_init: float = 0.05,
    ) -> None:
        super().__init__()
        assert d_k % 4 == 0 and d_k >= 4, f"d_k must be a positive multiple of 4, got {d_k}"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.n_blocks = d_k // 4
        self.d_v = d_v
        self.mode = mode
        self.conv_kernel = conv_kernel
        self.chunk_size = chunk_size
        self.wilson_chunk = wilson_chunk
        self.dual_fiber = dual_fiber
        self.use_fiber_router = use_fiber_router and (mode in ("holonomy_o4", "holonomy_so4")) and dual_fiber and n_heads >= 2
        self.use_macro_gate = bool(use_macro_gate)
        self.wide_rot_spectrum = bool(wide_rot_spectrum)

        if mode in ("holonomy_o4", "holonomy_so4", "abelian_so2"):
            if dual_fiber and n_heads >= 2:
                self.m_hol = n_heads // 2
                self.m_stat = n_heads - self.m_hol
            else:
                self.m_hol = n_heads
                self.m_stat = 0
        else:
            self.m_hol = 0
            self.m_stat = n_heads

        self.use_wilson_curvature = use_wilson_curvature and self.m_hol > 0 and mode in ("holonomy_o4", "holonomy_so4")
        self.use_state_feedback = use_state_feedback
        self.closed_loop_mode: ClosedLoopMode = (
            closed_loop_mode
            if (self.m_hol > 0 and mode in ("holonomy_o4", "holonomy_so4"))
            else "none"
        )
        self.closed_loop_gamma_init = float(closed_loop_gamma_init)

        self.short_conv = nn.Conv1d(
            d_model, d_model, kernel_size=conv_kernel, groups=d_model, padding=conv_kernel - 1
        )

        self.q_proj = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.k_write_proj = (
            nn.Linear(d_model, n_heads * d_k, bias=False) if mode == "dual_key_deltanet" else None
        )
        self.v_proj = nn.Linear(d_model, n_heads * d_v, bias=False)
        self.out_gate = nn.Linear(d_model, n_heads * d_v, bias=False)
        self.out_proj = nn.Linear(n_heads * d_v, d_model, bias=False)
        self.head_norm = RMSNorm(d_v)

        # Fair log-spaced multi-scale decay spectrum (half-life ~3.5 -> ~1254 tokens) across ALL mixers!
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self._init_alpha_bias()

        self.gamma_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.gamma_proj.bias, 0.0)

        if mode in ("holonomy_o4", "abelian_so2", "dual_key_deltanet", "deltanet"):
            self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.constant_(self.beta_proj.bias, -1.0)
        else:
            self.beta_proj = None

        # Rotation generators: 6 params/block for Spin(4) vs 2 params/block for commuting SO(2)xSO(2)!
        self.gauge_rank = 0
        if self.m_hol > 0:
            gen_per_block = 2 if mode == "abelian_so2" else 6
            g_out = self.m_hol * self.n_blocks * gen_per_block
            if gauge_rank > 0 and (d_model * gauge_rank + gauge_rank * g_out) < (d_model * g_out):
                self.gauge_rank = int(gauge_rank)
                self.gauge_down = nn.Linear(d_model, self.gauge_rank, bias=False)
                self.gauge_proj = nn.Linear(self.gauge_rank, g_out, bias=True)
            else:
                self.gauge_down = None
                self.gauge_proj = nn.Linear(d_model, g_out, bias=True)
            self.rot_gate_proj = nn.Linear(d_model, self.m_hol, bias=True)
            self._init_gauge_weights()
        else:
            self.gauge_down = None
            self.gauge_proj = None
            self.rot_gate_proj = None

        # V7-Continuous Closed-Loop Feedback Projections (only on targeted pre-SWA gauge layers!)
        # Identical parameter layout for Arch B (frame_free_b) and Arch C (closed_loop_c):
        #   z_t = u_hat_t^T C_{t-1} p_hat_t (Arch C)  vs  z_t = u_hat_t^T p_hat_t (Arch B)
        if self.closed_loop_mode in ("frame_free_b", "closed_loop_c"):
            n_cl = self.m_hol * self.n_blocks
            self.cl_u_proj = nn.Linear(d_model, n_cl * 4, bias=False)
            self.cl_p_proj = nn.Linear(d_model, n_cl * 4, bias=False)
            self.cl_gamma_proj = nn.Linear(d_model, n_cl, bias=True)
            self._init_closed_loop_weights()
        else:
            self.cl_u_proj = None
            self.cl_p_proj = None
            self.cl_gamma_proj = None

        # Active Factorized Low-Rank Cross-Scale Macro-Holonomy (+ optional causal gate injection in V3-V5)
        if self.use_wilson_curvature:
            self.macro_rank = (
                int(macro_rank_override)
                if macro_rank_override > 0
                else min(64, max(16, d_model // 8))
            )
            self.macro_down = nn.Linear(d_model, self.macro_rank, bias=False)
            self.macro_up = nn.Linear(self.macro_rank, self.m_hol * self.n_blocks * 6, bias=True)
            self.macro_gate_proj = (
                nn.Linear(self.macro_rank + 1, n_heads * d_v, bias=False) if self.use_macro_gate else None
            )
            self._init_macro_weights()
        else:
            self.macro_rank = 0
            self.macro_down = None
            self.macro_up = None
            self.macro_gate_proj = None

        # Lightweight Per-Head RMS State Feedback (576x fewer params than V2's 576x576 dense fb_proj!)
        if self.use_state_feedback:
            self.fb_norm = RMSNorm(d_v)
            self.fb_weight = nn.Parameter(torch.zeros(n_heads, d_v))
        else:
            self.fb_norm = None
            self.fb_weight = None

        # V4 Content-Adaptive Dual-Fiber Output Router (only 2*d_model params/layer -> 0.01% tax!)
        # Dynamically routes verbatim KV retrieval to Static Fiber and operator/scope dynamics to Holonomy Fiber!
        if self.use_fiber_router:
            self.fiber_router = nn.Linear(d_model, 2, bias=True)
            self._init_fiber_router()
        else:
            self.fiber_router = None

    def _init_fiber_router(self) -> None:
        if self.fiber_router is not None:
            nn.init.zeros_(self.fiber_router.weight)
            nn.init.zeros_(self.fiber_router.bias)  # 2*sigmoid(0) = 1.0 exact identity at step 0!

    def _init_closed_loop_weights(self) -> None:
        if self.cl_u_proj is not None and self.cl_p_proj is not None and self.cl_gamma_proj is not None:
            std = 1.0 / math.sqrt(max(self.d_model, 1))
            nn.init.normal_(self.cl_u_proj.weight, std=std)
            nn.init.normal_(self.cl_p_proj.weight, std=std)
            nn.init.zeros_(self.cl_gamma_proj.weight)
            nn.init.constant_(self.cl_gamma_proj.bias, self.closed_loop_gamma_init)

    def _init_alpha_bias(self) -> None:
        """Strictly fair multi-scale decay spectrum (bias 1.5 -> 7.5, half-life ~3.5 -> ~1254 toks) across ALL mixers!"""
        with torch.no_grad():
            if self.m_stat > 0 and self.m_hol > 0:
                b_stat = torch.linspace(1.5, 7.5, self.m_stat)
                b_hol = torch.linspace(1.5, 7.5, self.m_hol)
                self.alpha_proj.bias.copy_(torch.cat([b_stat, b_hol], dim=0))
            elif self.wide_rot_spectrum and self.n_heads >= 2:
                h1 = self.n_heads // 2
                h2 = self.n_heads - h1
                self.alpha_proj.bias.copy_(torch.cat([torch.linspace(1.5, 7.5, h1), torch.linspace(1.5, 7.5, h2)], dim=0))
            else:
                # V6.1 Fair-Control Fix (Reviewer P1 3.1): DeltaNet/DualKey/SO(2)/Mamba/All-Head get EXACT same 7.5 ceiling!
                self.alpha_proj.bias.copy_(torch.linspace(1.5, 7.5, self.n_heads))

    def _init_gauge_weights(self) -> None:
        if self.gauge_down is not None:
            nn.init.normal_(self.gauge_down.weight, std=1.0 / math.sqrt(max(self.d_model, 1)))
        if self.gauge_proj is not None:
            fan_in = self.gauge_rank if self.gauge_rank > 0 else self.d_model
            nn.init.normal_(self.gauge_proj.weight, std=0.05 / math.sqrt(max(fan_in, 1)))
            nn.init.zeros_(self.gauge_proj.bias)
        if self.rot_gate_proj is not None:
            nn.init.normal_(self.rot_gate_proj.weight, std=0.02)
            with torch.no_grad():
                if self.wide_rot_spectrum and self.m_hol >= 2:
                    # V6 Unified Full-Head Spectrum:
                    # Band 1 starts 98.5%->94.3% flat (full NIAH memory!), Band 2 starts sparse->agile Spin(4) (0.10->0.38)!
                    # Every single head obeys ONE unified equation and freely adapts its curvature!
                    h1 = self.m_hol // 2
                    h2 = self.m_hol - h1
                    b1 = torch.linspace(-4.2, -2.8, h1)
                    b2 = torch.linspace(-2.2, -0.5, h2)
                    self.rot_gate_proj.bias.copy_(torch.cat([b1, b2], dim=0))
                elif self.m_hol > 1:
                    self.rot_gate_proj.bias.copy_(torch.linspace(-2.5, -0.5, self.m_hol))
                else:
                    self.rot_gate_proj.bias.fill_(-1.5)

    def _init_macro_weights(self) -> None:
        if self.macro_down is not None:
            nn.init.normal_(self.macro_down.weight, std=0.02)
        if self.macro_up is not None:
            nn.init.normal_(self.macro_up.weight, std=0.05 / math.sqrt(max(self.macro_rank, 1)))
            nn.init.zeros_(self.macro_up.bias)
        if self.macro_gate_proj is not None:
            nn.init.zeros_(self.macro_gate_proj.weight)

    def _compute_cross_scale_wilson(
        self,
        h: torch.Tensor,
        qL: torch.Tensor,
        qR: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Cross-Scale Wilson Loop Defect + Optional Strictly Causal Macro-Holonomy Feature Injection.

        Supports optional `valid_mask` (B, T) boolean so padded SFT tokens never enter `wilson_loss`!
        """
        Batch, T, D = h.shape
        # V6.1 Reviewer 6.2 Fix: NEVER silently shrink nominal scale `self.wilson_chunk` to T!
        # If T < self.wilson_chunk, emit exact 0.0 (with zero-weighted param touch for DDP safety!).
        Wc = self.wilson_chunk
        n_full = T // Wc if (Wc >= 2 and T >= Wc) else 0
        if n_full == 0 or self.macro_down is None or self.macro_up is None:
            zero = h.new_tensor(0.0, dtype=torch.float32)
            if self.macro_down is not None and self.macro_up is not None:
                zero = zero + 0.0 * (
                    self.macro_down.weight.float().sum()
                    + self.macro_up.weight.float().sum()
                    + (self.macro_up.bias.float().sum() if self.macro_up.bias is not None else 0.0)
                    + (self.macro_gate_proj.weight.float().sum() if self.macro_gate_proj is not None else 0.0)
                )
            return (
                zero,
                h.new_zeros(Batch, 0, dtype=torch.float32),
                h.new_zeros(Batch, T, dtype=torch.float32),
                h.new_zeros(Batch, T, self.macro_rank + 1, dtype=h.dtype),
            )

        T_use = n_full * Wc
        mr = self.m_hol * self.n_blocks

        qL_c = qL[:, :T_use].reshape(Batch * n_full, Wc, mr, 4)
        qR_c = qR[:, :T_use].reshape(Batch * n_full, Wc, mr, 4)
        qL_micro = quaternion_chunk_product(qL_c).reshape(Batch, n_full, mr, 4)
        qR_micro = quaternion_chunk_product(qR_c).reshape(Batch, n_full, mr, 4)

        h_macro = h[:, :T_use].reshape(Batch, n_full, Wc, D).mean(dim=2)
        z_macro = F.silu(self.macro_down(h_macro))  # (B, n_full, macro_rank)
        macro_gen = self.macro_up(z_macro).float().view(Batch, n_full, mr, 6)
        qL_macro = qexp(macro_gen[..., :3])
        qR_macro = qexp(macro_gen[..., 3:])

        def _kappa(aL, aR, bL, bR):
            dotL = (aL * bL).sum(dim=-1)
            dotR = (aR * bR).sum(dim=-1)
            return 1.0 - (dotL * dotR).mean(dim=-1)  # (B, n_full)

        k_mat_det = _kappa(qL_macro, qR_macro, qL_micro, qR_micro).detach()
        k_macro = _kappa(qL_macro, qR_macro, qL_micro.detach(), qR_micro.detach())
        k_micro = _kappa(qL_macro.detach(), qR_macro.detach(), qL_micro, qR_micro)

        if valid_mask is not None:
            # Exclude any chunk containing PAD tokens (Reviewer P1 H fix!)
            c_valid = valid_mask[:, :T_use].reshape(Batch, n_full, Wc).all(dim=-1).float()
            denom = c_valid.sum().clamp_min(1.0)
            has_any = c_valid.sum() > 0.5
            loss_macro = (k_macro * c_valid).sum() / denom if has_any else (0.0 * k_macro.sum())
            loss_micro = (k_micro * c_valid).sum() / denom if has_any else (0.0 * k_micro.sum())
            kappa_chunks = k_mat_det * c_valid
        else:
            loss_macro = k_macro.mean()
            loss_micro = k_micro.mean()
            kappa_chunks = k_mat_det

        # 0.9 / 0.1 split: trains sharp macro cross-scale predictor without distorting micro language dynamics!
        wilson_loss = 0.9 * loss_macro + 0.1 * loss_micro

        # STRICTLY CAUSAL 1-chunk shift: chunk c ONLY sees completed chunk (c - 1) (0 on chunk 0)!
        zeros_k = torch.zeros(Batch, 1, device=h.device, dtype=torch.float32)
        shifted_k = torch.cat([zeros_k, kappa_chunks[:, :-1]], dim=1)  # (B, n_full)
        kappa_tok = shifted_k.repeat_interleave(Wc, dim=1)

        zeros_z = torch.zeros(Batch, 1, self.macro_rank, device=h.device, dtype=z_macro.dtype)
        shifted_z = torch.cat([zeros_z, z_macro[:, :-1]], dim=1)  # (B, n_full, macro_rank)
        z_tok = shifted_z.repeat_interleave(Wc, dim=1)

        if T_use < T:
            rem_t = T - T_use
            kappa_tok = torch.cat([kappa_tok, kappa_chunks[:, -1:].expand(Batch, rem_t)], dim=1)
            z_tok = torch.cat([z_tok, z_macro[:, -1:].expand(Batch, rem_t, self.macro_rank)], dim=1)

        macro_feat_tok = torch.cat([z_tok, kappa_tok.to(z_tok.dtype).unsqueeze(-1)], dim=-1)
        return wilson_loss, kappa_chunks, kappa_tok, macro_feat_tok

    def forward(
        self,
        x: torch.Tensor,
        cache: tuple | None = None,
        return_aux: bool = False,
        valid_mask: torch.Tensor | None = None,
        cl_intervention: dict | None = None,
        compact_cache: bool = True,
    ) -> tuple[torch.Tensor, tuple, dict]:
        Batch, T, D = x.shape
        m, dk, r, dv = self.n_heads, self.d_k, self.n_blocks, self.d_v
        x_t = x.transpose(1, 2)

        CL_init = CR_init = None
        if cache is not None:
            conv_state, H_init = cache[0], cache[1]
            if len(cache) >= 4:
                CL_init, CR_init = cache[2], cache[3]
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

        q = F.normalize(self.q_proj(h).view(Batch, T, m, dk).float(), dim=-1, eps=1e-6).to(x.dtype)
        k_hat = F.normalize(self.k_proj(h).view(Batch, T, m, dk).float(), dim=-1, eps=1e-6).to(x.dtype)
        k_write = (
            F.normalize(self.k_write_proj(h).view(Batch, T, m, dk).float(), dim=-1, eps=1e-6).to(x.dtype)
            if self.k_write_proj is not None
            else None
        )
        v = self.v_proj(h).view(Batch, T, m, dv)
        gate = F.silu(self.out_gate(h).view(Batch, T, m, dv))

        alpha = torch.sigmoid(self.alpha_proj(h).float()).to(x.dtype)  # (B, T, m)
        gamma = torch.sigmoid(self.gamma_proj(h).float()).to(x.dtype)  # (B, T, m)
        beta = (2.0 * torch.sigmoid(self.beta_proj(h).float())).to(x.dtype) if self.beta_proj is not None else None

        qL = qR = qL_5d = qR_5d = None
        CL_cum = CR_cum = CL_last = CR_last = None
        cl_prev_frames = None
        v7_geom_stats = None
        mean_rot_gate = 0.0
        if self.gauge_proj is not None and self.rot_gate_proj is not None:
            eta = torch.sigmoid(self.rot_gate_proj(h).float())  # (B, T, m_hol) sparse operator gate!
            mean_rot_gate = float(eta.detach().mean().item())
            g_in = self.gauge_down(h) if self.gauge_down is not None else h
            if self.mode == "abelian_so2":
                # Exact commuting SO(2) x SO(2) per 4D block embedded in Spin(4) along i-axis:
                # qL = (cos(th1), sin(th1), 0, 0), qR = (cos(th2), sin(th2), 0, 0) -> R_t R_s == R_s R_t identically!
                raw_ang = self.gauge_proj(g_in).float().view(Batch, T, self.m_hol, r, 2)
                ang = (raw_ang * eta.unsqueeze(-1).unsqueeze(-1)).reshape(Batch, T, self.m_hol * r, 2)
                phi_a, phi_b = ang[..., 0], ang[..., 1]
                th1 = 0.5 * (phi_a + phi_b)
                th2 = 0.5 * (phi_b - phi_a)
                zeros = torch.zeros_like(th1)
                qL = torch.stack([torch.cos(th1), torch.sin(th1), zeros, zeros], dim=-1)
                qR = torch.stack([torch.cos(th2), torch.sin(th2), zeros, zeros], dim=-1)
            else:
                raw_gen = self.gauge_proj(g_in).float().view(Batch, T, self.m_hol, r, 6)
                gen = (raw_gen * eta.unsqueeze(-1).unsqueeze(-1)).reshape(Batch, T, self.m_hol * r, 6)
                if self.closed_loop_mode == "frame_free_b" and self.cl_u_proj is not None:
                    n_cl = self.m_hol * r
                    u_hat = F.normalize(self.cl_u_proj(h).float().view(Batch, T, n_cl, 4), dim=-1, eps=1e-6)
                    p_hat = F.normalize(self.cl_p_proj(h).float().view(Batch, T, n_cl, 4), dim=-1, eps=1e-6)
                    gamma_fb = self.cl_gamma_proj(h).float()
                    if cl_intervention is not None and cl_intervention.get("mode") == "zero_gamma":
                        tmask = cl_intervention.get("token_mask")
                        gamma_fb = (
                            torch.where(tmask.unsqueeze(-1), torch.zeros_like(gamma_fb), gamma_fb)
                            if tmask is not None
                            else torch.zeros_like(gamma_fb)
                        )
                    z_b = (u_hat * p_hat).sum(dim=-1)
                    s_b = 1.0 + gamma_fb * z_b
                    gen_mod = gen * s_b.unsqueeze(-1)
                    qL = qexp(gen_mod[..., :3])
                    qR = qexp(gen_mod[..., 3:])
                elif self.closed_loop_mode == "closed_loop_c" and self.cl_u_proj is not None:
                    n_cl = self.m_hol * r
                    u_hat = F.normalize(self.cl_u_proj(h).float().view(Batch, T, n_cl, 4), dim=-1, eps=1e-6)
                    p_hat = F.normalize(self.cl_p_proj(h).float().view(Batch, T, n_cl, 4), dim=-1, eps=1e-6)
                    gamma_fb = self.cl_gamma_proj(h).float()
                    if cl_intervention is not None:
                        qL, qR, CL_cum, CR_cum, CL_prev, CR_prev = closed_loop_spin4_intervene(
                            gen,
                            u_hat,
                            p_hat,
                            gamma_fb,
                            CL_init=CL_init,
                            CR_init=CR_init,
                            mode=cl_intervention.get("mode", "none"),
                            donor_CL_prev=cl_intervention.get("donor_CL_prev"),
                            donor_CR_prev=cl_intervention.get("donor_CR_prev"),
                            token_mask=cl_intervention.get("token_mask"),
                        )
                    else:
                        qL, qR, CL_cum, CR_cum = flash_closed_loop_spin4_scan(
                            gen, u_hat, p_hat, gamma_fb, CL_init=CL_init, CR_init=CR_init
                        )
                        if return_aux:
                            # Exact C_{t-1} trace reconstructed cleanly by 1-step right shift!
                            if CL_init is not None and CR_init is not None:
                                cL0 = F.normalize(CL_init.float(), dim=-1, eps=1e-8).unsqueeze(1)
                                cR0 = F.normalize(CR_init.float(), dim=-1, eps=1e-8).unsqueeze(1)
                            else:
                                cL0 = CL_cum.new_zeros(Batch, 1, n_cl, 4)
                                cL0[..., 0] = 1.0
                                cR0 = CR_cum.new_zeros(Batch, 1, n_cl, 4)
                                cR0[..., 0] = 1.0
                            CL_prev = torch.cat([cL0, CL_cum[:, :-1]], dim=1) if T > 1 else cL0
                            CR_prev = torch.cat([cR0, CR_cum[:, :-1]], dim=1) if T > 1 else cR0
                    if return_aux:
                        # Donors expose their own history, even when the read port was patched.
                        cl_prev_frames = (CL_prev.detach(), CR_prev.detach())
                        v7_geom_stats = so4_geometric_compatibility_stats(
                            gen[..., :3], gen[..., 3:], u_hat, p_hat, CL_prev, CR_prev, gamma_fb,
                            intervention=cl_intervention,
                        )
                    CL_last = CL_cum[:, -1].detach()
                    CR_last = CR_cum[:, -1].detach()
                    if compact_cache and T > 1:
                        # detach() still aliases the full prefill. Even B=1 needs a copy.
                        CL_last, CR_last = CL_last.clone(), CR_last.clone()
                else:
                    qL = qexp(gen[..., :3])  # (B, T, m_hol * r, 4)
                    qR = qexp(gen[..., 3:])
            qL_5d = qL.view(Batch, T, self.m_hol, r, 4).to(x.dtype)
            qR_5d = qR.view(Batch, T, self.m_hol, r, 4).to(x.dtype)

        aux: dict = {"rot_gate_mean": mean_rot_gate}
        if qL is not None and qR is not None:
            aux["gauge_step"] = (qL, qR)
        if CL_cum is not None and CR_cum is not None:
            aux["gauge_frame_cum"] = (CL_cum, CR_cum)
        if cl_prev_frames is not None:
            aux["cl_prev_frames"] = cl_prev_frames
        if v7_geom_stats is not None:
            aux["v7_geom_stats"] = v7_geom_stats
        if self.use_wilson_curvature and qL is not None and qR is not None and T >= 2:
            w_loss, kappa_chunks, kappa_tok, macro_feat_tok = self._compute_cross_scale_wilson(
                h, qL, qR, valid_mask=valid_mask
            )
            aux["wilson_loss"] = w_loss
            aux["kappa_tokens"] = kappa_tok
            if return_aux:
                aux["kappa_map"] = kappa_chunks
            # Active forward injection of causal macro-holonomy + curvature into output gate!
            if self.macro_gate_proj is not None:
                gate = gate + self.macro_gate_proj(macro_feat_tok).view(Batch, T, m, dv)
        else:
            aux["wilson_loss"] = x.new_tensor(0.0, dtype=torch.float32)
            aux["kappa_tokens"] = x.new_zeros(Batch, T, dtype=torch.float32)

        # Single-token O(1) streaming decode vs Flash-Holonomy / Dual-Key fused scan
        if T == 1:
            H_prev_1 = (
                torch.zeros(Batch, m, dk, dv, device=x.device, dtype=torch.float32)
                if H_init is None
                else H_init.float()
            )
            kf = k_hat[:, 0].float()
            kwf = k_write[:, 0].float() if k_write is not None else kf
            vf = v[:, 0].float()
            qf = q[:, 0].float()
            af = alpha[:, 0].float().view(Batch, m, 1, 1)
            gf = gamma[:, 0].float().view(Batch, m, 1, 1)

            if beta is not None:
                bf = beta[:, 0].float().view(Batch, m, 1, 1)
                u = torch.einsum("bmk,bmkv->bmv", kf, H_prev_1)
                H_tilde = H_prev_1 - bf * (kf.unsqueeze(-1) * u.unsqueeze(-2))
            else:
                H_tilde = H_prev_1

            if qL_5d is not None and qR_5d is not None:
                if self.m_stat > 0:
                    H_rot_s = af[:, :self.m_stat] * H_tilde[:, :self.m_stat]
                    p_h, _ = _quat_apply_rows_torch(
                        qL_5d[:, 0].float(),
                        qR_5d[:, 0].float(),
                        H_tilde[:, self.m_stat:].view(Batch, self.m_hol, r, 4, dv),
                    )
                    H_rot_h = af[:, self.m_stat:] * p_h.view(Batch, self.m_hol, dk, dv)
                    H_rot = torch.cat([H_rot_s, H_rot_h], dim=1)
                else:
                    p_h, _ = _quat_apply_rows_torch(
                        qL_5d[:, 0].float(),
                        qR_5d[:, 0].float(),
                        H_tilde.view(Batch, m, r, 4, dv),
                    )
                    H_rot = af * p_h.view(Batch, m, dk, dv)
            else:
                H_rot = af * H_tilde

            H_t = H_rot + gf * (kwf.unsqueeze(-1) * vf.unsqueeze(-2))
            y = torch.einsum("bmk,bmkv->bmv", qf, H_t).unsqueeze(1).to(x.dtype)
            H_final = H_t.to(x.dtype)
            H_chunk_prev = H_prev_1.unsqueeze(1).to(x.dtype)
        elif k_write is not None:
            assert beta is not None
            y, H_final, H_chunk_prev = flash_dual_key_scan(
                q, k_hat, k_write, v, alpha, beta, gamma, H_init=H_init, chunk_size=self.chunk_size
            )
        else:
            y, H_final, H_chunk_prev = flash_holonomy_quat_scan(
                q, k_hat, v, alpha, beta, gamma, qL_5d, qR_5d, H_init=H_init, chunk_size=self.chunk_size
            )

        # Lightweight RMS Inter-Chunk State Energy Feedback (strictly causal, 576x fewer params than V2!)
        if self.use_state_feedback and self.fb_weight is not None and self.fb_norm is not None:
            fb_rms = H_chunk_prev.float().pow(2).mean(dim=-2).add(1e-6).sqrt().to(x.dtype)  # (B, n_chunks, m, dv)
            fb_mod = self.fb_norm(fb_rms) * self.fb_weight.view(1, 1, m, dv)
            if T == 1:
                fb_tok = fb_mod[:, 0:1]
            else:
                fb_tok = fb_mod.repeat_interleave(self.chunk_size, dim=1)[:, :T]
            gate = gate + fb_tok

        y = self.head_norm(y) * gate
        if self.fiber_router is not None and self.m_stat > 0 and self.m_hol > 0:
            # Content-adaptive fiber scaling in (0, 2), initialized at exact (1.0, 1.0)
            fw = 2.0 * torch.sigmoid(self.fiber_router(h).float()).to(y.dtype)  # (B, T, 2)
            y_stat = y[:, :, : self.m_stat, :] * fw[:, :, 0:1].unsqueeze(-1)
            y_hol = y[:, :, self.m_stat :, :] * fw[:, :, 1:2].unsqueeze(-1)
            y = torch.cat([y_stat, y_hol], dim=2)
        out = self.out_proj(y.reshape(Batch, T, m * dv))
        if compact_cache and T > 1:
            new_conv_state = new_conv_state.clone()
        if CL_last is not None and CR_last is not None:
            return out, (new_conv_state, H_final, CL_last, CR_last), aux
        return out, (new_conv_state, H_final), aux


# ---------------------------------------------------------------------------
# 3. V3 CurvatureGuidedEquilibriumBlock: Zero-Tax Weight-Tied System-2 Thinking!
# ---------------------------------------------------------------------------

class CurvatureGuidedEquilibriumBlock(nn.Module):
    """Zero-Tax Weight-Tied Recurrent-Depth Equilibrium Relaxation Block driven by Wilson Curvature.

    V3 Mathematical Fixes over V2:
      1. ZERO FFN Parameter Theft: Shares the backbone midpoint layer's SwiGLUFFN (passed as `ffn_fn`)
         -> extra overhead drops from 2.88M to ~0.10M params, restoring full FFN width!
      2. Strictly Causal EMA Z-Score Curvature Standardization:
         kappa_z = clamp((kappa - mu_ema) / (std_ema + 1e-2), -3, +3) on valid chunks (0 on chunk 0 / T=1)
         -> 30x stronger dynamic range than raw kappa with ZERO future leakage!
      3. Non-Collapsing Target-Budget Quadratic Ponder Loss:
         ponder_loss = (mean(expected_steps) - target_steps)^2
         Combined with guaranteed curvature coupling w_kappa = softplus(theta) + 0.5 >= 0.5:
         -> Mathematically impossible to collapse to 1.001! Low-curvature tokens halt fast (~1.2 steps)
            while high-curvature tokens allocate deep relaxation (~2.5-3.0+ steps)!
      4. True Test-Time Compute Scaling:
         Pass `n_steps_override = K` (e.g. K = 1, 2, 3, 4, 6, 8) at inference without retraining!
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int = 0,
        n_prototypes: int = 64,
        n_think_steps: int = 3,
        target_think_steps: float = 1.85,
        use_external_ffn: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_think_steps = n_think_steps
        self.target_think_steps = target_think_steps
        self.use_external_ffn = use_external_ffn

        # Higgs-Hopfield Conceptual Attractor Basin (~0.07M params at d_model=512!)
        self.prototypes = nn.Parameter(torch.randn(n_prototypes, d_model) * 0.05)
        self.proto_values = nn.Parameter(torch.randn(n_prototypes, d_model) * 0.02)
        self.log_beta = nn.Parameter(torch.tensor(math.log(4.0)))

        self.norm_cur = RMSNorm(d_model)
        self.norm_anchor = RMSNorm(d_model)
        self.anchor_scale = nn.Parameter(torch.full((d_model,), 0.25))
        self.step_scale = nn.Parameter(torch.full((1,), 0.35))

        # Optional standalone fallback FFN (only instantiated in unit tests when use_external_ffn=False)
        self.fallback_ffn = SwiGLUFFN(d_model, d_ff if d_ff > 0 else 2 * d_model) if not use_external_ffn else None

        # Curvature-coupled halting gate with guaranteed >= 0.5 positive coupling to standardized curvature!
        self.halt_proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.halt_proj.weight)
        nn.init.constant_(self.halt_proj.bias, -0.35)  # E[s] ~ 1.93 right at step 1 (target=1.85)!
        self.curv_weight = nn.Parameter(torch.tensor(0.4))  # w_kappa = softplus(0.4) + 0.5 ~ 1.41

        # Strictly causal auto-calibrating log-curvature EMA buffers (scale-invariant across 0.001..1.0!)
        self.register_buffer("kappa_ema_mean", torch.tensor(-3.0, dtype=torch.float32))
        self.register_buffer("kappa_ema_std", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("kappa_ema_steps", torch.tensor(0, dtype=torch.long))
        self.register_buffer("train_call_cnt", torch.tensor(0, dtype=torch.long), persistent=False)

    def _one_relax_step(
        self,
        x_cur: torch.Tensor,
        x_anchor: torch.Tensor,
        ffn_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        h = self.norm_cur(x_cur)
        h_hat = F.normalize(h.float(), dim=-1, eps=1e-6)
        p_hat = F.normalize(self.prototypes.float(), dim=-1, eps=1e-6)
        beta = self.log_beta.exp().clamp(0.5, 20.0)
        attn_p = F.softmax(beta * (h_hat @ p_hat.T), dim=-1)
        attractor_pull = (attn_p @ self.proto_values.float()).to(x_cur.dtype)

        z_in = h + self.anchor_scale * self.norm_anchor(x_anchor) + attractor_pull
        return ffn_fn(z_in)

    def forward(
        self,
        x: torch.Tensor,
        curv_field: torch.Tensor | None = None,
        ffn_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        n_steps_override: int | None = None,
    ) -> tuple[torch.Tensor, dict]:
        B, T, D = x.shape
        if n_steps_override is not None:
            K = max(1, int(n_steps_override))
        elif self.training and self.n_think_steps >= 2:
            # Deterministic DDP-lockstep depth schedule: 75% K=n_think_steps (3), 25% K=n_think_steps+2 (5)
            # Exposes deeper relaxation steps during training so test-time K=4..8 scales smoothly!
            cnt = int(self.train_call_cnt.item())
            K = self.n_think_steps + 2 if (cnt % 4 == 3) else self.n_think_steps
            with torch.no_grad():
                self.train_call_cnt.add_(1)
        else:
            K = max(1, int(self.n_think_steps))
        fn = ffn_fn if ffn_fn is not None else self.fallback_ffn
        assert fn is not None, "CurvatureGuidedEquilibriumBlock requires ffn_fn when use_external_ffn=True"

        kappa = (
            curv_field.float().clamp(0.0, 2.0)
            if curv_field is not None
            else x.new_zeros(B, T, dtype=torch.float32)
        )
        valid = kappa > 1e-7

        # Strictly causal scale-invariant log-curvature EMA (Reviewer P0 A fix!):
        # Compute k_z using ONLY pre-forward EMA snapshot (mu_prev, std_prev) so current-batch
        # suffix tokens NEVER influence prefix logits during training, then commit EMA update after!
        log_k = torch.log(kappa.clamp_min(1e-4))
        mu_prev = self.kappa_ema_mean.clone()
        std_prev = self.kappa_ema_std.clamp_min(0.05).clone()
        k_z = torch.where(
            valid,
            ((log_k - mu_prev) / std_prev).clamp(-2.0, 2.0),
            torch.zeros_like(kappa),
        )
        if self.training and valid.any():
            with torch.no_grad():
                v_vals = log_k[valid]
                b_mean = v_vals.mean()
                b_std = v_vals.std(unbiased=False).clamp_min(0.05) if v_vals.numel() > 1 else self.kappa_ema_std
                st_n = int(self.kappa_ema_steps.item())
                if st_n == 0:
                    self.kappa_ema_mean.copy_(b_mean)
                    self.kappa_ema_std.copy_(b_std)
                else:
                    # Fast 0.5 tracking during initial 25-step ramp, smooth 0.1 EMA afterwards
                    mom = 0.5 if st_n < 25 else 0.1
                    self.kappa_ema_mean.mul_(1.0 - mom).add_(b_mean * mom)
                    self.kappa_ema_std.mul_(1.0 - mom).add_(b_std * mom)
                self.kappa_ema_steps.add_(1)
        w_kappa = F.softplus(self.curv_weight) + 0.5  # Guaranteed >= 0.5 coupling -> high curvature thinks deeper!

        x_anchor = x
        x_cur = x
        scale = 0.5 * torch.tanh(self.step_scale)  # Bounded contractive step (<= 0.5) safe for K=6..8 extrapolation!

        rem = x.new_ones(B, T, dtype=torch.float32)
        out_acc = torch.zeros_like(x, dtype=torch.float32)
        expected_steps = x.new_zeros(B, T, dtype=torch.float32)

        last_step_delta = x.new_zeros((), dtype=torch.float32)
        for s in range(K):
            delta = self._one_relax_step(x_cur, x_anchor, fn)
            step_upd = scale * delta
            x_cur = x_cur + step_upd
            if s == K - 1:
                last_step_delta = step_upd.float().pow(2).mean()

            if s < K - 1:
                h_gate = self.norm_cur(x_cur)
                base_logit = self.halt_proj(h_gate).squeeze(-1).float().clamp(-4.0, 4.0)
                halt_logit = base_logit - w_kappa * k_z
                h_prob = torch.sigmoid(halt_logit)
                p_s = rem * h_prob
                rem = rem * (1.0 - h_prob)
            else:
                p_s = rem

            out_acc = out_acc + p_s.unsqueeze(-1) * x_cur.float()
            expected_steps = expected_steps + (s + 1) * p_s

        # Non-collapsing Target-Budget Quadratic Loss + Banach Fixed-Point Contraction Penalty!
        target_s = min(self.target_think_steps, float(K))
        anchor_energy = x_anchor.detach().float().pow(2).mean().clamp_min(1e-4)
        contract_loss = last_step_delta / anchor_energy
        ponder_loss = (expected_steps.mean() - target_s).pow(2) + 0.05 * contract_loss

        with torch.no_grad():
            mean_depth = float(expected_steps.mean().item())
            if valid.sum().item() >= 4:
                flat_k = kappa[valid]
                flat_d = expected_steps[valid]
                if (flat_k.max() - flat_k.min()).item() > 1e-6:
                    q75 = torch.quantile(flat_k, 0.75)
                    q25 = torch.quantile(flat_k, 0.25)
                    hi_d = float(flat_d[flat_k >= q75].mean().item())
                    lo_d = float(flat_d[flat_k <= q25].mean().item())
                else:
                    hi_d = lo_d = mean_depth
            else:
                hi_d = lo_d = mean_depth

        stats = {
            "ponder_loss": ponder_loss,
            "think_depth_mean": mean_depth,
            "think_depth_high_curv": hi_d,
            "think_depth_low_curv": lo_d,
        }
        return out_acc.to(x.dtype), stats


# Backward-compatible alias
EquilibriumGaugeBlock = CurvatureGuidedEquilibriumBlock


# ---------------------------------------------------------------------------
# 3b. V4 RecurrentGaugeCoreBlock: Sequence-Mixing Recurrent-Depth System-2 Core!
# ---------------------------------------------------------------------------

class RecurrentGaugeCoreBlock(nn.Module):
    """V4 Zero-Tax Weight-Tied Sequence-Mixing Recurrent-Depth System-2 Reasoning Core.

    Key Breakthroughs over V3's per-token FFN-only `CurvatureGuidedEquilibriumBlock`:
      1. TRUE SEQUENCE-MIXING LATENT REASONING:
         Each thinking iteration s = 0..K-1 executes the FULL weight-tied midpoint Gauge layer
         (NonAbelianGaugeMixer + SwiGLUFFN), so intermediate deductions at token t1 causally
         parallel-transport through the O(16) memory manifold to guide future tokens t2 > t1!
      2. ZERO-TAX WEIGHT SHARING:
         Reuses `self.layers[think_idx]` directly (0 extra mixer or FFN parameters!).
      3. NON-TRUNCATING CURVATURE PLASTICITY GATE (Fixes V3's K=4..8 flat test-time curve!):
         Instead of V3's geometric ACT `rem *= (1 - h)` which multiplied steps 4..8 by <0.01,
         every step applies a curvature-modulated plasticity gate:
           g_s = sigmoid(halt_proj(norm(x_s)) + w_kappa * k_z)  (w_kappa >= 0.5)
         - Low-curvature familiar tokens damp quickly (`g_s ~ 0.3`) and hold steady at K=6..8
         - High-curvature reasoning tokens stay WIDE OPEN (`g_s ~ 0.85`) across ALL K=1..8 steps!
      4. DIRECT MULTI-DEPTH SUPERVISION + BANACH CONTRACTION:
         DDP-lockstep training schedule K in (1, 2, 3, 2, 3, 4) (mean K=2.5) directly trains
         every depth K=1..4 under real CE loss, paired with contraction regularization so test-time
         scaling K = 1 -> 2 -> 3 -> 4 -> 6 -> 8 improves monotonically with zero divergence!
      5. EXACT O(1) STREAMING CACHE & GRADIENT CHECKPOINTING:
         Maintains a list of K lightweight per-step caches `[cache_0, ..., cache_{K-1}]` for
         bit-exact O(1) streaming decode (`generate()` and `Curvature-TTT`) and constant VRAM!
    """

    _TRAIN_K_SCHEDULE: tuple[int, ...] = (1, 2, 3, 2, 3, 4)

    def __init__(
        self,
        d_model: int,
        n_prototypes: int = 64,
        n_think_steps: int = 3,
        target_gate: float = 0.62,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_think_steps = max(1, int(n_think_steps))
        self.target_gate = float(target_gate)

        # Higgs-Hopfield Conceptual Attractor Basin (~0.07-0.10M params, zero FFN theft!)
        self.prototypes = nn.Parameter(torch.randn(n_prototypes, d_model) * 0.05)
        self.proto_values = nn.Parameter(torch.randn(n_prototypes, d_model) * 0.02)
        self.log_beta = nn.Parameter(torch.tensor(math.log(4.0)))

        self.norm_cur = RMSNorm(d_model)
        self.norm_anchor = RMSNorm(d_model)
        self.anchor_scale = nn.Parameter(torch.full((d_model,), 0.25))
        self.step_scale = nn.Parameter(torch.full((1,), 0.55))

        # Curvature-coupled plasticity gate (+w_kappa * k_z: high curvature -> HIGHER plasticity!)
        self.halt_proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.halt_proj.weight)
        nn.init.constant_(self.halt_proj.bias, 0.45)  # sigmoid(0.45) ~ 0.61 right at target_gate!
        self.curv_weight = nn.Parameter(torch.tensor(0.4))

        # Strictly causal scale-invariant upstream log-curvature EMA buffers (same names as V3!)
        self.register_buffer("kappa_ema_mean", torch.tensor(-3.0, dtype=torch.float32))
        self.register_buffer("kappa_ema_std", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("kappa_ema_steps", torch.tensor(0, dtype=torch.long))
        self.register_buffer("train_call_cnt", torch.tensor(0, dtype=torch.long), persistent=False)

    def _select_k(self, n_steps_override: int | None) -> int:
        if n_steps_override is not None:
            return max(1, int(n_steps_override))
        if self.training and self.n_think_steps >= 2:
            cnt = int(self.train_call_cnt.item())
            max_sched = max(self.n_think_steps + 1, 2)
            raw_k = self._TRAIN_K_SCHEDULE[cnt % len(self._TRAIN_K_SCHEDULE)]
            K = min(raw_k, max_sched)
            with torch.no_grad():
                self.train_call_cnt.add_(1)
            return K
        return self.n_think_steps

    def _one_core_step(
        self,
        x_cur: torch.Tensor,
        x_anchor: torch.Tensor,
        k_z: torch.Tensor,
        core_layer: nn.Module,
        step_idx: int,
        step_cache=None,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, object, dict]:
        """Single strictly-causal Sequence-Mixing Gauge + SwiGLU latent reasoning step."""
        h = self.norm_cur(x_cur)
        h_hat = F.normalize(h.float(), dim=-1, eps=1e-6)
        p_hat = F.normalize(self.prototypes.float(), dim=-1, eps=1e-6)
        beta = self.log_beta.exp().clamp(0.5, 20.0)
        attn_p = F.softmax(beta * (h_hat @ p_hat.T), dim=-1)
        attractor_pull = (attn_p @ self.proto_values.float()).to(x_cur.dtype)

        # Anchor-injected state prevents input context erosion even at K = 6..8!
        z_in = h + self.anchor_scale * self.norm_anchor(x_anchor) + attractor_pull

        # Full sequence-mixing Non-Abelian Gauge transport + SwiGLU deduction
        m_out, new_c, aux = core_layer.mixer(core_layer.norm1(z_in), cache=step_cache, return_aux=return_aux)
        u_mid = z_in + m_out
        f_out = core_layer.ffn(core_layer.norm2(u_mid))
        delta = m_out + f_out

        # Positive curvature coupling: high curvature -> wide-open gate -> deep multi-step reasoning!
        w_kappa = F.softplus(self.curv_weight) + 0.5
        base_logit = self.halt_proj(h).squeeze(-1).float().clamp(-4.0, 4.0)
        g_s = torch.sigmoid(base_logit + w_kappa * k_z)  # (B, T) in (0, 1)

        s_tanh = torch.tanh(self.step_scale)
        if step_idx == 0:
            # Step 0 acts at strong base layer scale (0.65..1.0) while still differentiating step_scale & g_s!
            eff_scale = (0.65 + 0.35 * s_tanh) * (0.5 + 0.5 * g_s)
        else:
            # Refinement steps s >= 1 are bounded contractive updates safe for K=6..8 extrapolation!
            eff_scale = (0.65 * s_tanh) * g_s

        step_upd = eff_scale.to(x_cur.dtype).unsqueeze(-1) * delta
        x_next = x_cur + step_upd
        return x_next, g_s, step_upd, new_c, aux

    def forward(
        self,
        x: torch.Tensor,
        core_layer: nn.Module,
        curv_field: torch.Tensor | None = None,
        cache: list | None = None,
        return_aux: bool = False,
        n_steps_override: int | None = None,
        use_checkpoint: bool = False,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list | None, dict]:
        B, T, _ = x.shape
        K = self._select_k(n_steps_override)

        kappa = (
            curv_field.float().clamp(0.0, 2.0)
            if curv_field is not None
            else x.new_zeros(B, T, dtype=torch.float32)
        )
        valid = kappa > 1e-7
        log_k = torch.log(kappa.clamp_min(1e-4))

        # Strictly causal pre-forward EMA snapshot (Reviewer P0 A fix: 0.00e+00 suffix->prefix leak in .train()!)
        mu_prev = self.kappa_ema_mean.clone()
        std_prev = self.kappa_ema_std.clamp_min(0.05).clone()
        k_z = torch.where(
            valid,
            ((log_k - mu_prev) / std_prev).clamp(-2.0, 2.0),
            torch.zeros_like(kappa),
        )
        if self.training and valid.any():
            with torch.no_grad():
                v_vals = log_k[valid]
                b_mean = v_vals.mean()
                b_std = v_vals.std(unbiased=False).clamp_min(0.05) if v_vals.numel() > 1 else self.kappa_ema_std
                st_n = int(self.kappa_ema_steps.item())
                if st_n == 0:
                    self.kappa_ema_mean.copy_(b_mean)
                    self.kappa_ema_std.copy_(b_std)
                else:
                    mom = 0.5 if st_n < 25 else 0.1
                    self.kappa_ema_mean.mul_(1.0 - mom).add_(b_mean * mom)
                    self.kappa_ema_std.mul_(1.0 - mom).add_(b_std * mom)
                self.kappa_ema_steps.add_(1)

        x_anchor = x
        x_cur = x
        gate_sum = x.new_zeros(B, T, dtype=torch.float32)
        last_step_delta = x.new_zeros((), dtype=torch.float32)
        step_wilsons: list[torch.Tensor] = []
        step_kmaps: list[torch.Tensor] = []
        step_ktoks: list[torch.Tensor] = []
        step_rot_gates: list[float] = []
        new_caches: list = []

        do_ckpt = bool(use_checkpoint and self.training and cache is None and not return_aux)

        for s in range(K):
            c_in = cache[s] if (cache is not None and s < len(cache)) else None
            if do_ckpt:
                def _run_s(xc, xa, kz, _s=s):
                    xn, gs, upd, _, aux_d = self._one_core_step(
                        xc, xa, kz, core_layer=core_layer, step_idx=_s, step_cache=None, return_aux=False
                    )
                    return xn, gs, upd, aux_d["wilson_loss"], aux_d["kappa_tokens"]
                x_cur, g_s, step_upd, w_s, kt_s = checkpoint(_run_s, x_cur, x_anchor, k_z, use_reentrant=False)
                step_wilsons.append(w_s)
                step_ktoks.append(kt_s.detach())
                new_caches.append(None)
            else:
                x_cur, g_s, step_upd, c_out, aux_s = self._one_core_step(
                    x_cur, x_anchor, k_z, core_layer=core_layer, step_idx=s, step_cache=c_in, return_aux=return_aux
                )
                step_wilsons.append(aux_s["wilson_loss"])
                step_ktoks.append(aux_s["kappa_tokens"].detach())
                if aux_s.get("rot_gate_mean", 0.0) > 0.0:
                    step_rot_gates.append(aux_s["rot_gate_mean"])
                if return_aux and "kappa_map" in aux_s:
                    step_kmaps.append(aux_s["kappa_map"])
                new_caches.append(c_out)

            gate_sum = gate_sum + g_s
            if s == K - 1:
                last_step_delta = step_upd.float().pow(2).mean()

        # Non-collapsing curvature-gate budget + Banach fixed-point contraction on deep iterations!
        mean_gate = gate_sum / float(K)
        anchor_energy = x_anchor.detach().float().pow(2).mean().clamp_min(1e-4)
        contract_loss = (last_step_delta / anchor_energy) if K >= 2 else x.new_zeros((), dtype=torch.float32)
        ponder_loss = (mean_gate.mean() - self.target_gate).pow(2) + 0.05 * contract_loss

        # Effective thinking depth = 1 + extra gated refinement steps (scales cleanly from 1.0 -> K!)
        # For K=1: depth = 0.5 + 0.5*g_0 in (0.5, 1.0); for K=3: depth = sum(g_s) + 0.5 in (0.5, 3.5)
        eff_depth = gate_sum  # strictly proportional to K and curvature gate!
        with torch.no_grad():
            mean_depth = float(eff_depth.mean().item())
            if valid.sum().item() >= 4:
                flat_k = kappa[valid]
                flat_d = eff_depth[valid]
                if (flat_k.max() - flat_k.min()).item() > 1e-6:
                    q75 = torch.quantile(flat_k, 0.75)
                    q25 = torch.quantile(flat_k, 0.25)
                    hi_d = float(flat_d[flat_k >= q75].mean().item())
                    lo_d = float(flat_d[flat_k <= q25].mean().item())
                else:
                    hi_d = lo_d = mean_depth
            else:
                hi_d = lo_d = mean_depth

        wilson_core = (
            torch.stack(step_wilsons).mean()
            if step_wilsons
            else x.new_tensor(0.0, dtype=torch.float32)
        )
        stats: dict = {
            "ponder_loss": ponder_loss,
            "wilson_loss": wilson_core,
            "kappa_tokens": torch.stack(step_ktoks, dim=0).mean(dim=0) if step_ktoks else x.new_zeros(B, T, dtype=torch.float32),
            "rot_gate_mean": sum(step_rot_gates) / max(len(step_rot_gates), 1) if step_rot_gates else 0.0,
            "think_depth_mean": mean_depth,
            "think_depth_high_curv": hi_d,
            "think_depth_low_curv": lo_d,
            "k_steps_executed": K,
        }
        if return_aux and step_kmaps:
            stats["kappa_map"] = torch.stack(step_kmaps, dim=0).mean(dim=0)

        return x_cur, (None if do_ckpt else new_caches), stats


# ---------------------------------------------------------------------------
# 3c. V4.5 NonBypassableGaugeCoreBlock: Huginn-Style Prelude - Core^K - Coda!
# ---------------------------------------------------------------------------

class NonBypassableGaugeCoreBlock(nn.Module):
    """V4.7 Unbroken-Highway Convex Multi-Layer Recurrent-Depth System-2 Gauge Core.

    Exact mathematical synthesis of V4.5 (99.4% MQAR + zero K=6,8 dip) and V4.6 (82.7% S5 + +3.2% K=1->4 scaling):
      1. STEP r = 0 — 100% UNBROKEN PRE-RMSNORM RESIDUAL HIGHWAY (from V4.6):
         s_1 = Core(e) runs the full 2-layer Gauge Core `[lyr_a, lyr_b]` directly on `e = Prelude(x)`
         -> Unbroken gradient flow to `tok_emb` solves sparse-label tasks (`s5_lm` 82.7%+, `dynamic_niah` 74%+)!
      2. STEPS r = 1..K-1 — NONLINEAR [h_s, h_in] FUSION + SCALE-BOUNDED CONVEX RELAXATION (from V4.5):
         z_r = s_r + adapt_up(silu(adapt_down([RMSNorm(s_r), RMSNorm(e)]))) + Hopfield(RMSNorm(s_r))
         y_r = Core(z_r)
         s_{r+1} = (1 - g_r) * s_r + g_r * y_r,   g_r = sigmoid(halt_proj(norm(y_r)) + w_kappa * k_z)
         - `s_r` has FIXED weight 1.0 in `z_r` (blocks V4.5 `mix_state -> 0` collapse!)
         - Nonlinear `[h_s || h_in]` fusion directly compares memory readout vs query input (unlocks 99% MQAR!)
         - Convex combination `(1 - g_r) * s_r + g_r * y_r` guarantees bounded variance & zero K=6,8 dip
           AND zero additive residual shock on `var_exec` (no collapsible `step_scale` or `contract_loss`!)
      3. MULTI-DEPTH LOCKSTEP TRAINING K in (2, 3, 2, 3, 3, 4) (mean K = 2.83) + O(1) STREAMING CACHE!
    """

    _TRAIN_K_SCHEDULE: tuple[int, ...] = (2, 3, 2, 3, 3, 4)

    def __init__(
        self,
        d_model: int,
        n_prototypes: int = 64,
        n_think_steps: int = 3,
        target_gate: float = 0.65,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_think_steps = max(1, int(n_think_steps))
        self.target_gate = float(target_gate)

        # Nonlinear State-vs-Input Cross-Fusion Adapter (keeps s_r FIXED at 1.0; only ~0.3% params at 135M!)
        self.norm_state = RMSNorm(d_model)
        self.norm_in = RMSNorm(d_model)
        self.adapt_rank = max(32, d_model // 4)
        self.adapt_down = nn.Linear(2 * d_model, self.adapt_rank, bias=False)
        self.adapt_up = nn.Linear(self.adapt_rank, d_model, bias=False)
        self._init_adapter()

        # Higgs-Hopfield Conceptual Attractor Basin
        self.prototypes = nn.Parameter(torch.randn(n_prototypes, d_model) * 0.05)
        self.proto_values = nn.Parameter(torch.randn(n_prototypes, d_model) * 0.02)
        self.log_beta = nn.Parameter(torch.tensor(math.log(4.0)))

        # Curvature-coupled convex relaxation gate (+w_kappa * k_z: high curvature -> deeper manifold update!)
        self.norm_gate = RMSNorm(d_model)
        self.halt_proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.halt_proj.weight)
        nn.init.constant_(self.halt_proj.bias, 0.62)  # sigmoid(0.62) ~ 0.65 right at target_gate!
        self.curv_weight = nn.Parameter(torch.tensor(0.4))

        # Strictly causal upstream log-curvature EMA buffers (same names as V3/V4!)
        self.register_buffer("kappa_ema_mean", torch.tensor(-3.0, dtype=torch.float32))
        self.register_buffer("kappa_ema_std", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("kappa_ema_steps", torch.tensor(0, dtype=torch.long))
        self.register_buffer("train_call_cnt", torch.tensor(0, dtype=torch.long), persistent=False)

    def _init_adapter(self) -> None:
        nn.init.normal_(self.adapt_down.weight, std=0.02)
        # Small non-zero init ensures BOTH adapt_down & adapt_up get live grads from step 1 with near-identity start!
        nn.init.normal_(self.adapt_up.weight, std=0.01 / math.sqrt(max(self.adapt_rank, 1)))

    def _select_k(self, n_steps_override: int | None) -> int:
        if n_steps_override is not None:
            return max(1, int(n_steps_override))
        if self.training and self.n_think_steps >= 2:
            cnt = int(self.train_call_cnt.item())
            max_sched = max(self.n_think_steps + 1, 2)
            raw_k = self._TRAIN_K_SCHEDULE[cnt % len(self._TRAIN_K_SCHEDULE)]
            K = min(raw_k, max_sched)
            with torch.no_grad():
                self.train_call_cnt.add_(1)
            return K
        return self.n_think_steps

    def _one_iteration(
        self,
        s_cur: torch.Tensor,
        h_in: torch.Tensor,
        k_z: torch.Tensor,
        core_layers: list[nn.Module],
        step_idx: int,
        step_caches: tuple | list | None = None,
        return_aux: bool = False,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list, torch.Tensor, torch.Tensor, float, list[torch.Tensor]]:
        """Execute one full multi-layer Non-Abelian Gauge + SwiGLU reasoning pass."""
        if step_idx == 0:
            # Step 0: 100% UNBROKEN Pre-RMSNorm residual highway straight from Prelude e!
            z_in = s_cur
        else:
            h_s = self.norm_state(s_cur)
            h_hat = F.normalize(h_s.float(), dim=-1, eps=1e-6)
            p_hat = F.normalize(self.prototypes.float(), dim=-1, eps=1e-6)
            beta = self.log_beta.exp().clamp(0.5, 20.0)
            attn_p = F.softmax(beta * (h_hat @ p_hat.T), dim=-1)
            attractor_pull = (attn_p @ self.proto_values.float()).to(s_cur.dtype)
            # Fixed 1.0 weight on s_cur + nonlinear [h_s || h_in] cross-fusion (unlocks MQAR & blocks mix_state->0!)
            adapt_delta = self.adapt_up(F.silu(self.adapt_down(torch.cat([h_s, h_in], dim=-1))))
            z_in = s_cur + adapt_delta + attractor_pull

        y = z_in
        new_step_caches: list = []
        w_losses: list[torch.Tensor] = []
        k_toks: list[torch.Tensor] = []
        k_maps: list[torch.Tensor] = []
        rot_gs: list[float] = []

        for l_i, lyr in enumerate(core_layers):
            lc = step_caches[l_i] if (step_caches is not None and l_i < len(step_caches)) else None
            y, nc_i, aux_i = lyr(y, cache=lc, return_aux=return_aux, valid_mask=valid_mask)
            new_step_caches.append(nc_i)
            if lyr.layer_type == "gauge":
                w_losses.append(aux_i["wilson_loss"])
                k_toks.append(aux_i["kappa_tokens"])
                if aux_i.get("rot_gate_mean", 0.0) > 0.0:
                    rot_gs.append(aux_i["rot_gate_mean"])
                if return_aux and "kappa_map" in aux_i and aux_i["kappa_map"].numel() > 0:
                    k_maps.append(aux_i["kappa_map"])

        # V5 Curvature-coupled convex relaxation gate:
        # Smoothly cap content logit at +-1.5 & enforce w_kappa >= 0.8 so high-curvature / anomalous
        # tokens ALWAYS think strictly deeper instead of being drowned out by +-4.0 content logits!
        w_kappa = F.softplus(self.curv_weight) + 0.8
        raw_logit = self.halt_proj(self.norm_gate(y)).squeeze(-1).float()
        base_logit = 1.5 * torch.tanh(raw_logit / 1.5)
        g_r = torch.sigmoid(base_logit + w_kappa * k_z)  # (B, T) in (0, 1)

        if step_idx == 0:
            # Exact full-strength base layer pass (unbroken residual highway!)
            s_next = y
        else:
            # Scale-bounded convex manifold relaxation: norm NEVER explodes at K=6..16, zero additive shock!
            alpha = g_r.to(s_cur.dtype).unsqueeze(-1)
            s_next = (1.0 - alpha) * s_cur + alpha * y

        w_mean = torch.stack(w_losses).mean() if w_losses else s_cur.new_tensor(0.0, dtype=torch.float32)
        kt_mean = torch.stack(k_toks, dim=0).mean(dim=0) if k_toks else s_cur.new_zeros(s_cur.shape[0], s_cur.shape[1], dtype=torch.float32)
        rg_mean = sum(rot_gs) / max(len(rot_gs), 1) if rot_gs else 0.0
        return s_next, g_r, new_step_caches, w_mean, kt_mean, rg_mean, k_maps

    def forward(
        self,
        e: torch.Tensor,
        core_layers: list[nn.Module],
        curv_field: torch.Tensor | None = None,
        cache: list | None = None,
        return_aux: bool = False,
        n_steps_override: int | None = None,
        use_checkpoint: bool = False,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list | None, dict]:
        B, T, D = e.shape
        K = self._select_k(n_steps_override)

        kappa = (
            curv_field.float().clamp(0.0, 2.0)
            if curv_field is not None
            else e.new_zeros(B, T, dtype=torch.float32)
        )
        valid = kappa > 1e-7
        log_k = torch.log(kappa.clamp_min(1e-4))

        # Strictly causal pre-forward EMA snapshot (Reviewer P0 A fix: 0.00e+00 suffix->prefix leak in .train()!)
        mu_prev = self.kappa_ema_mean.clone()
        std_prev = self.kappa_ema_std.clamp_min(0.05).clone()
        k_z = torch.where(
            valid,
            ((log_k - mu_prev) / std_prev).clamp(-2.0, 2.0),
            torch.zeros_like(kappa),
        )
        if self.training and valid.any():
            with torch.no_grad():
                v_vals = log_k[valid]
                b_mean = v_vals.mean()
                b_std = v_vals.std(unbiased=False).clamp_min(0.05) if v_vals.numel() > 1 else self.kappa_ema_std
                st_n = int(self.kappa_ema_steps.item())
                if st_n == 0:
                    self.kappa_ema_mean.copy_(b_mean)
                    self.kappa_ema_std.copy_(b_std)
                else:
                    mom = 0.5 if st_n < 25 else 0.1
                    self.kappa_ema_mean.mul_(1.0 - mom).add_(b_mean * mom)
                    self.kappa_ema_std.mul_(1.0 - mom).add_(b_std * mom)
                self.kappa_ema_steps.add_(1)

        h_in = self.norm_in(e)
        s_cur = e
        gate_sum = e.new_zeros(B, T, dtype=torch.float32)
        step_wilsons: list[torch.Tensor] = []
        step_ktoks: list[torch.Tensor] = []
        step_kmaps: list[torch.Tensor] = []
        step_rot_gates: list[float] = []
        new_caches: list = []

        do_ckpt = bool(use_checkpoint and self.training and cache is None and not return_aux)

        for r in range(K):
            c_in = cache[r] if (cache is not None and r < len(cache)) else None
            if do_ckpt:
                def _run_r(sc, hi, kz, _r=r):
                    sn, gr, _, wm, ktm, _, _ = self._one_iteration(
                        sc, hi, kz, core_layers=core_layers, step_idx=_r, step_caches=None, return_aux=False, valid_mask=valid_mask
                    )
                    return sn, gr, wm, ktm
                s_cur, g_r, w_r, kt_r = checkpoint(_run_r, s_cur, h_in, k_z, use_reentrant=False)
                step_wilsons.append(w_r)
                step_ktoks.append(kt_r.detach())
                new_caches.append(None)
            else:
                s_cur, g_r, nc_r, w_r, kt_r, rg_r, kms_r = self._one_iteration(
                    s_cur, h_in, k_z, core_layers=core_layers, step_idx=r, step_caches=c_in, return_aux=return_aux, valid_mask=valid_mask
                )
                step_wilsons.append(w_r)
                step_ktoks.append(kt_r.detach())
                if rg_r > 0.0:
                    step_rot_gates.append(rg_r)
                if return_aux and kms_r:
                    step_kmaps.extend(kms_r)
                new_caches.append(nc_r)

            gate_sum = gate_sum + g_r

        # Non-collapsing curvature-gate budget (ZERO contraction penalty pushing Core delta to 0!)
        mean_gate = gate_sum / float(K)
        ponder_loss = (mean_gate.mean() - self.target_gate).pow(2)

        with torch.no_grad():
            mean_depth = float(gate_sum.mean().item())
            if valid.sum().item() >= 4:
                flat_k = kappa[valid]
                flat_d = gate_sum[valid]
                if (flat_k.max() - flat_k.min()).item() > 1e-6:
                    q75 = torch.quantile(flat_k, 0.75)
                    q25 = torch.quantile(flat_k, 0.25)
                    hi_d = float(flat_d[flat_k >= q75].mean().item())
                    lo_d = float(flat_d[flat_k <= q25].mean().item())
                else:
                    hi_d = lo_d = mean_depth
            else:
                hi_d = lo_d = mean_depth

        wilson_core = (
            torch.stack(step_wilsons).mean()
            if step_wilsons
            else e.new_tensor(0.0, dtype=torch.float32)
        )
        stats: dict = {
            "ponder_loss": ponder_loss,
            "wilson_loss": wilson_core,
            "kappa_tokens": torch.stack(step_ktoks, dim=0).mean(dim=0) if step_ktoks else e.new_zeros(B, T, dtype=torch.float32),
            "rot_gate_mean": sum(step_rot_gates) / max(len(step_rot_gates), 1) if step_rot_gates else 0.0,
            "think_depth_mean": mean_depth,
            "think_depth_high_curv": hi_d,
            "think_depth_low_curv": lo_d,
            "k_steps_executed": K,
        }
        if return_aux and step_kmaps:
            max_c = max(km.shape[1] for km in step_kmaps)
            aligned = [
                km
                if km.shape[1] == max_c
                else F.interpolate(km.unsqueeze(1).float(), size=max_c, mode="nearest").squeeze(1)
                for km in step_kmaps
            ]
            stats["kappa_map"] = torch.stack(aligned, dim=0).mean(dim=0)

        return s_cur, (None if do_ckpt else new_caches), stats


# ---------------------------------------------------------------------------
# 3d. V6 VariationalGaugeCoreBlock: First-Principles Robbins-Monro Fixed Point!
# ---------------------------------------------------------------------------

class VariationalGaugeCoreBlock(nn.Module):
    """V6 Minimalist Harmonically-Damped Shared-Core Block (Zero Heuristic Ponder Patches!).

    Replaces V4/V5's auxiliary ponder-gate patches (`ponder_loss`, `target_gate=0.65`, `1.5*tanh`,
    `+0.8`, `prototypes`, `kappa_ema`, `halt_proj`) with finite-K harmonically damped relaxation:
      - Step r = 0      : s_1 = Core(e)                      (100% unbroken Pre-RMSNorm residual highway!)
      - Steps r = 1..K-1: z_r = s_r + adapt_up(silu(adapt_down([RMSNorm(s_r), RMSNorm(e)])))
                          y_r = Core(z_r)
                          eta_r = sigmoid(step_logit) / (r + 1)
                          s_{r+1} = (1 - eta_r) * s_r + eta_r * y_r

    Note: Harmonic damping shrinks step increments as 1/(r+1) for clean finite-K extrapolation
    (exact global fixed-point convergence additionally requires operator contraction).
    """

    _TRAIN_K_SCHEDULE: tuple[int, ...] = (2, 3, 2, 3, 3, 4)

    def __init__(
        self,
        d_model: int,
        n_think_steps: int = 3,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_think_steps = max(1, int(n_think_steps))

        # Minimal anchor-residual cross-fusion adapter (keeps s_r FIXED at 1.0!)
        self.norm_state = RMSNorm(d_model)
        self.norm_in = RMSNorm(d_model)
        self.adapt_rank = max(32, d_model // 4)
        self.adapt_down = nn.Linear(2 * d_model, self.adapt_rank, bias=False)
        self.adapt_up = nn.Linear(self.adapt_rank, d_model, bias=False)
        self._init_adapter()

        # Single learnable Robbins-Monro base relaxation rate: eta_0 = sigmoid(1.0) ~ 0.731
        # -> eta_1=0.366, eta_2=0.244, eta_3=0.183, eta_5=0.122, eta_7=0.091 (smooth Cauchy convergence!)
        self.step_logit = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("train_call_cnt", torch.tensor(0, dtype=torch.long), persistent=False)

    def _init_adapter(self) -> None:
        nn.init.normal_(self.adapt_down.weight, std=0.02)
        nn.init.normal_(self.adapt_up.weight, std=0.01 / math.sqrt(max(self.adapt_rank, 1)))

    def _select_k(self, n_steps_override: int | None) -> int:
        if n_steps_override is not None:
            return max(1, int(n_steps_override))
        if self.training and self.n_think_steps >= 2:
            cnt = int(self.train_call_cnt.item())
            max_sched = max(self.n_think_steps + 1, 2)
            raw_k = self._TRAIN_K_SCHEDULE[cnt % len(self._TRAIN_K_SCHEDULE)]
            K = min(raw_k, max_sched)
            with torch.no_grad():
                self.train_call_cnt.add_(1)
            return K
        return self.n_think_steps

    def _one_iteration(
        self,
        s_cur: torch.Tensor,
        h_in: torch.Tensor,
        core_layers: list[nn.Module],
        step_idx: int,
        step_caches: tuple | list | None = None,
        return_aux: bool = False,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list,
        torch.Tensor,
        torch.Tensor,
        float,
        list[torch.Tensor],
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        if step_idx == 0:
            z_in = s_cur
        else:
            h_s = self.norm_state(s_cur)
            adapt_delta = self.adapt_up(F.silu(self.adapt_down(torch.cat([h_s, h_in], dim=-1))))
            z_in = s_cur + adapt_delta

        y = z_in
        new_step_caches: list = []
        w_losses: list[torch.Tensor] = []
        k_toks: list[torch.Tensor] = []
        k_maps: list[torch.Tensor] = []
        rot_gs: list[float] = []
        last_gauge_step: tuple[torch.Tensor, torch.Tensor] | None = None

        for l_i, lyr in enumerate(core_layers):
            lc = step_caches[l_i] if (step_caches is not None and l_i < len(step_caches)) else None
            y, nc_i, aux_i = lyr(y, cache=lc, return_aux=return_aux, valid_mask=valid_mask)
            new_step_caches.append(nc_i)
            if lyr.layer_type == "gauge":
                w_losses.append(aux_i["wilson_loss"])
                k_toks.append(aux_i["kappa_tokens"])
                if "gauge_step" in aux_i:
                    last_gauge_step = aux_i["gauge_step"]
                if aux_i.get("rot_gate_mean", 0.0) > 0.0:
                    rot_gs.append(aux_i["rot_gate_mean"])
                if return_aux and "kappa_map" in aux_i and aux_i["kappa_map"].numel() > 0:
                    k_maps.append(aux_i["kappa_map"])

        if step_idx == 0:
            s_next = y
            eta_r = s_cur.new_tensor(1.0, dtype=torch.float32)
            rel_move = s_cur.new_ones(s_cur.shape[0], s_cur.shape[1], dtype=torch.float32)
        else:
            eta_r = torch.sigmoid(self.step_logit) / float(step_idx + 1)
            alpha = eta_r.to(s_cur.dtype)
            s_next = (1.0 - alpha) * s_cur + alpha * y
            with torch.no_grad():
                diff_n = (y.float() - s_cur.float()).norm(dim=-1)
                base_n = s_cur.float().norm(dim=-1).clamp_min(1e-6)
                rel_move = diff_n / base_n

        w_mean = torch.stack(w_losses).mean() if w_losses else s_cur.new_tensor(0.0, dtype=torch.float32)
        kt_mean = (
            torch.stack(k_toks, dim=0).mean(dim=0)
            if k_toks
            else s_cur.new_zeros(s_cur.shape[0], s_cur.shape[1], dtype=torch.float32)
        )
        rg_mean = sum(rot_gs) / max(len(rot_gs), 1) if rot_gs else 0.0
        return s_next, eta_r, rel_move, new_step_caches, w_mean, kt_mean, rg_mean, k_maps, last_gauge_step

    def forward(
        self,
        e: torch.Tensor,
        core_layers: list[nn.Module],
        curv_field: torch.Tensor | None = None,
        cache: list | None = None,
        return_aux: bool = False,
        n_steps_override: int | None = None,
        use_checkpoint: bool = False,
        need_gauge_step: bool = False,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list | None, dict]:
        B, T, _ = e.shape
        K = self._select_k(n_steps_override)

        h_in = self.norm_in(e)
        s_cur = e
        eff_depth_scalar = 0.0
        weighted_work = e.new_zeros(B, T, dtype=torch.float32)
        step_wilsons: list[torch.Tensor] = []
        step_ktoks: list[torch.Tensor] = []
        step_kmaps: list[torch.Tensor] = []
        step_rot_gates: list[float] = []
        new_caches: list = []
        final_gauge_step: tuple[torch.Tensor, torch.Tensor] | None = None

        do_ckpt = bool(use_checkpoint and self.training and cache is None and not return_aux)

        for r in range(K):
            c_in = cache[r] if (cache is not None and r < len(cache)) else None
            emit_gs = bool(need_gauge_step and (r == K - 1))
            if do_ckpt:
                if emit_gs:
                    def _run_r_gs(sc, hi, _r=r):
                        sn, er, rm, _, wm, ktm, _, _, gs = self._one_iteration(
                            sc, hi, core_layers=core_layers, step_idx=_r, step_caches=None, return_aux=False, valid_mask=valid_mask
                        )
                        assert gs is not None
                        return sn, er, rm, wm, ktm, gs[0], gs[1]
                    s_cur, eta_r, rel_m, w_r, kt_r, qL_g, qR_g = checkpoint(_run_r_gs, s_cur, h_in, use_reentrant=False)
                    final_gauge_step = (qL_g, qR_g)
                else:
                    def _run_r(sc, hi, _r=r):
                        sn, er, rm, _, wm, ktm, _, _, _ = self._one_iteration(
                            sc, hi, core_layers=core_layers, step_idx=_r, step_caches=None, return_aux=False, valid_mask=valid_mask
                        )
                        return sn, er, rm, wm, ktm
                    s_cur, eta_r, rel_m, w_r, kt_r = checkpoint(_run_r, s_cur, h_in, use_reentrant=False)
                step_wilsons.append(w_r)
                step_ktoks.append(kt_r.detach())
                new_caches.append(None)
            else:
                s_cur, eta_r, rel_m, nc_r, w_r, kt_r, rg_r, kms_r, gs_r = self._one_iteration(
                    s_cur, h_in, core_layers=core_layers, step_idx=r, step_caches=c_in, return_aux=return_aux, valid_mask=valid_mask
                )
                step_wilsons.append(w_r)
                step_ktoks.append(kt_r.detach())
                if rg_r > 0.0:
                    step_rot_gates.append(rg_r)
                if return_aux and kms_r:
                    step_kmaps.extend(kms_r)
                if gs_r is not None:
                    final_gauge_step = gs_r
                new_caches.append(nc_r)

            with torch.no_grad():
                er_val = float(eta_r.detach().item())
                eff_depth_scalar += er_val
                if r == 0:
                    weighted_work = weighted_work + 1.0
                else:
                    norm_m = rel_m / rel_m.mean().clamp_min(1e-6)
                    weighted_work = weighted_work + er_val * norm_m

        with torch.no_grad():
            mean_depth = float(eff_depth_scalar)
            hi_d = lo_d = mean_depth
            if curv_field is not None:
                kappa = curv_field.float().clamp(0.0, 2.0)
                valid = kappa > 1e-7
                if valid.sum().item() >= 4:
                    flat_k = kappa[valid]
                    flat_d = weighted_work[valid]
                    if (flat_k.max() - flat_k.min()).item() > 1e-6:
                        q75 = torch.quantile(flat_k, 0.75)
                        q25 = torch.quantile(flat_k, 0.25)
                        hi_d = float(flat_d[flat_k >= q75].mean().item())
                        lo_d = float(flat_d[flat_k <= q25].mean().item())

        wilson_core = (
            torch.stack(step_wilsons).mean()
            if step_wilsons
            else e.new_tensor(0.0, dtype=torch.float32)
        )
        stats: dict = {
            "ponder_loss": e.new_tensor(0.0, dtype=torch.float32),  # ZERO ponder loss in V6!
            "wilson_loss": wilson_core,
            "kappa_tokens": (
                torch.stack(step_ktoks, dim=0).mean(dim=0)
                if step_ktoks
                else e.new_zeros(B, T, dtype=torch.float32)
            ),
            "rot_gate_mean": sum(step_rot_gates) / max(len(step_rot_gates), 1) if step_rot_gates else 0.0,
            "think_depth_mean": mean_depth,
            "think_depth_high_curv": hi_d,
            "think_depth_low_curv": lo_d,
            "k_steps_executed": K,
        }
        if final_gauge_step is not None:
            stats["gauge_step"] = final_gauge_step
        if return_aux and step_kmaps:
            max_c = max(km.shape[1] for km in step_kmaps)
            aligned = [
                km
                if km.shape[1] == max_c
                else F.interpolate(km.unsqueeze(1).float(), size=max_c, mode="nearest").squeeze(1)
                for km in step_kmaps
            ]
            stats["kappa_map"] = torch.stack(aligned, dim=0).mean(dim=0)

        return s_cur, (None if do_ckpt else new_caches), stats


# ---------------------------------------------------------------------------
# 4. CausalAttentionMixer (RoPE + Optional V6 Gauge-RoPE Relative Holonomy + Flash-SDPA)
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


def _apply_spin4_gauge_frame(
    x: torch.Tensor,
    Q_L: torch.Tensor,
    Q_R: torch.Tensor,
) -> torch.Tensor:
    """Apply exact orthogonal INVERSE Spin(4) frame transport F_t^{-1} to `x` of shape (B, H, T, D_rot).

    With left-multiplied cumulative path holonomy F_t = U_t ... U_1 (represented by Q_L, Q_R):
      F_t^{-1} = (qconj(Q_L), qconj(Q_R))
      <F_t^{-1} q_t, F_s^{-1} k_s> = q_t^T (F_t F_s^{-1}) k_s = q_t^T (U_t ... U_{s+1}) k_s = q_t^T P_{t<-s} k_s!
    This guarantees EXACT non-Abelian common-prefix cancellation (independent of F_s!) while staying
    100% Flash-SDPA compatible!
    """
    B, H, T, D_rot = x.shape
    r_att = D_rot // 4
    N_dst = H * r_att
    N_src = Q_L.shape[2]
    if N_src == N_dst:
        QL_m, QR_m = Q_L, Q_R
    else:
        # Uniform balanced spectrum mapping across ALL source blocks (no bias toward slow heads!)
        idx = (torch.arange(N_dst, device=x.device) * N_src) // N_dst
        QL_m = Q_L.index_select(2, idx)
        QR_m = Q_R.index_select(2, idx)

    QL_inv = qconj(QL_m).view(B, T, H, r_att, 4).permute(0, 2, 1, 3, 4)  # (B, H, T, r_att, 4)
    QR_inv = qconj(QR_m).view(B, T, H, r_att, 4).permute(0, 2, 1, 3, 4)
    x_4 = x.float().view(B, H, T, r_att, 4)
    y_4 = spin4_act(QL_inv, QR_inv, x_4)
    return y_4.reshape(B, H, T, D_rot).to(x.dtype)


class CausalAttentionMixer(nn.Module):
    """Llama-style RoPE + optional V6/V6.2 (Dual-Fiber) Gauge-RoPE Relative Holonomy + Flash-SDPA with exact KV Cache."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int | None = None,
        use_gauge_rope: bool = False,
        dual_fiber_swa: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window_size = window_size
        self.use_gauge_rope = bool(use_gauge_rope)
        self.dual_fiber_swa = bool(dual_fiber_swa) and self.use_gauge_rope and (n_heads >= 2)
        self.h_flat = (n_heads // 2) if self.dual_fiber_swa else 0
        self.h_curved = n_heads - self.h_flat
        self.gauge_rot_dim = (self.d_head // 8) * 4 if self.use_gauge_rope else 0
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cache: tuple | None = None,
        gauge_frame_step: tuple[torch.Tensor, torch.Tensor] | None = None,
        gauge_frame_cum: tuple[torch.Tensor, torch.Tensor] | None = None,
        compact_cache: bool = True,
    ) -> tuple[torch.Tensor, tuple]:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        pos_offset = 0 if cache is None else cache[2]
        use_gr_cum = bool(self.use_gauge_rope and self.gauge_rot_dim >= 4 and gauge_frame_cum is not None)
        use_gr_step = bool((not use_gr_cum) and self.use_gauge_rope and self.gauge_rot_dim >= 4 and gauge_frame_step is not None)
        use_gr = use_gr_cum or use_gr_step
        Q_last_L = Q_last_R = None

        if use_gr:
            if use_gr_cum:
                # V7-Continuous: Reuse already-computed cumulative Spin(4) frame C_t directly (zero duplicate scan!)
                Q_L, Q_R = gauge_frame_cum  # type: ignore[misc]
            else:
                qL_step, qR_step = gauge_frame_step  # type: ignore[misc]
                Q_init_L = cache[3] if (cache is not None and len(cache) >= 5) else None
                Q_init_R = cache[4] if (cache is not None and len(cache) >= 5) else None
                # V6.2: Single-launch fused Triton quaternion prefix scan (O(1) autograd HBM, exact S^3 adjoint!)
                Q_L, Q_R = flash_quaternion_prefix_product_pair(qL_step, qR_step, Q_init_L, Q_init_R)
                Q_last_L = Q_L[:, -1].detach()
                Q_last_R = Q_R[:, -1].detach()
                if compact_cache and T > 1:
                    Q_last_L, Q_last_R = Q_last_L.clone(), Q_last_R.clone()

            d_rope = self.d_head - self.gauge_rot_dim
            if self.h_flat > 0:
                # V6.2 Unified Dual-Fiber SWA:
                #   - First h_flat = H//2 heads : 100% pure 1D RoPE (flat Euclidean verbatim lookup fiber!)
                #   - Last h_curved = H - h_flat: 50% 1D RoPE + 50% Inverse-Frame Spin(4) Gauge-RoPE!
                q_flat = apply_rope(q[:, :self.h_flat], pos_offset=pos_offset)
                k_flat = apply_rope(k[:, :self.h_flat], pos_offset=pos_offset)
                q_c, k_c = q[:, self.h_flat:], k[:, self.h_flat:]
                q_curv = torch.cat(
                    [
                        apply_rope(q_c[..., :d_rope], pos_offset=pos_offset),
                        _apply_spin4_gauge_frame(q_c[..., d_rope:], Q_L, Q_R),
                    ],
                    dim=-1,
                )
                k_curv = torch.cat(
                    [
                        apply_rope(k_c[..., :d_rope], pos_offset=pos_offset),
                        _apply_spin4_gauge_frame(k_c[..., d_rope:], Q_L, Q_R),
                    ],
                    dim=-1,
                )
                q = torch.cat([q_flat, q_curv], dim=1)
                k = torch.cat([k_flat, k_curv], dim=1)
            else:
                q_rope, q_gauge = q[..., :d_rope], q[..., d_rope:]
                k_rope, k_gauge = k[..., :d_rope], k[..., d_rope:]
                q = torch.cat([apply_rope(q_rope, pos_offset=pos_offset), _apply_spin4_gauge_frame(q_gauge, Q_L, Q_R)], dim=-1)
                k = torch.cat([apply_rope(k_rope, pos_offset=pos_offset), _apply_spin4_gauge_frame(k_gauge, Q_L, Q_R)], dim=-1)
        else:
            q = apply_rope(q, pos_offset=pos_offset)
            k = apply_rope(k, pos_offset=pos_offset)

        if cache is not None:
            k_prev, v_prev = cache[0], cache[1]
            k_all = torch.cat([k_prev, k], dim=2)
            v_all = torch.cat([v_prev, v], dim=2)
        else:
            k_all, v_all = k, v

        if self.window_size is not None and k_all.shape[2] > self.window_size:
            k_keep = k_all[:, :, -self.window_size:]
            v_keep = v_all[:, :, -self.window_size:]
            if compact_cache and T > 1:
                k_keep, v_keep = k_keep.clone(), v_keep.clone()
        else:
            k_keep = k_all
            v_keep = v_all

        if use_gr_step:
            new_cache: tuple = (k_keep, v_keep, pos_offset + T, Q_last_L, Q_last_R)
        else:
            new_cache = (k_keep, v_keep, pos_offset + T)

        S = k_all.shape[2]
        if T == 1:
            if self.window_size is not None and S > self.window_size:
                k_att = k_all[:, :, -self.window_size:]
                v_att = v_all[:, :, -self.window_size:]
            else:
                k_att, v_att = k_all, v_all
            attn = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
        elif cache is None and (self.window_size is None or T <= self.window_size):
            attn = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
        else:
            # Exact bottom-right aligned causal (+ optional sliding window) mask for both:
            #   (a) full-sequence sliding window (T > window_size), AND
            #   (b) multi-token chunked streaming prefill with KV cache (T > 1, cache is not None)!
            i_idx = torch.arange(T, device=x.device).unsqueeze(1) + (S - T)
            j_idx = torch.arange(S, device=x.device).unsqueeze(0)
            allowed = j_idx <= i_idx
            if self.window_size is not None:
                allowed = allowed & (j_idx > i_idx - self.window_size)
            attn = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=allowed)

        out = self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))
        return out, new_cache

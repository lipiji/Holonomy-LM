"""Holonomy-LM V3 Unified Model Suite: Zero-Geometry-Tax Dual-Fiber + Weight-Tied Recurrent-Depth Thinking.

V3 Architectural Breakthroughs over V2:
  1. Dual-Fiber Sparse-Gated O(16) Gauge-Memory:
       - 50% Static Gauge-Invariant Memory Heads (R_t = I): zero key scrambling, zero rotation FLOPs
       - 50% Sparse Operator-Gated Holonomy Heads (R_t = exp(sigmoid(g_t)*Omega_t)): rotates ONLY on
         state-mutating operators, scopes, negations & logic!
  2. Reclaimed FFN Capacity (6.4x lower geometry tax -> ~1.04M overhead vs V2's 6.63M!):
       - Weight-tied midpoint CurvatureGuidedEquilibriumBlock shares Layer[think_idx].ffn (0 duplicate FFN!)
       - Low-rank active macro-holonomy pathway feeds causal chunk dynamics forward into mixer gates!
       - Lightweight RMS per-head state feedback replaces V2's 1.99M dense fb_proj!
       - `small` holonomy_full FFN jumps from d_ff=1344 (16.5M) -> d_ff=1792 (22.0M), within ~3.5% of
         deltanet_hybrid / mamba_hybrid / llama_rope at the EXACT same ~57.5M total parameter budget!
  3. Non-Collapsing Curvature-Guided Test-Time Compute Scaling:
       - Causal EMA Z-score curvature + quadratic target-budget ponder loss (E[s] - 1.85)^2
       - Supports `think_steps_override=K` (K = 1, 2, 3, 4, 6, 8) at inference without retraining!

Supported Architectures (all calibrated within ~1-2% total param parity):
  1. holonomy_full   : V3 Flagship (Dual-Fiber O(16) + Active Wilson + Weight-Tied Thinking + SWA every 4L)
  2. holonomy_pure   : V3 Pure O(T) (Dual-Fiber O(16) + Active Wilson + Weight-Tied Thinking, ZERO attention)
  3. deltanet_hybrid : Strict Fair Control #1 (Identical d_k=16 DeltaNet + Log-Decay + SWA every 4L)
  4. mamba_hybrid    : Strict Fair Control #2 (Identical d_k=16 Abelian SSM + Log-Decay + SWA every 4L)
  5. llama_rope      : Strict Fair Control #3 (Llama-3 Pre-RMSNorm + RoPE + SwiGLU Transformer)
  6. deltanet        : Pure O(T) d_k=16 Gated DeltaNet baseline
  7. mamba_ssm       : Pure O(T) d_k=16 Abelian SSM baseline
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .gauge_layers import (
    CausalAttentionMixer,
    ClosedLoopMode,
    CurvatureGuidedEquilibriumBlock,
    MixerMode,
    NonAbelianGaugeMixer,
    NonBypassableGaugeCoreBlock,
    RMSNorm,
    RecurrentGaugeCoreBlock,
    SwiGLUFFN,
    VariationalGaugeCoreBlock,
)
from .lie_ops import pool_so4_geometry

V7_ARCHS = (
    "v7_open_a",
    "v7_framefree_b",
    "v7_closed_c",
    "v7_closed_c_g0",
)

ABLATION_ARCHS = (
    "ablate_deltanet",
    "ablate_dual_key",
    "ablate_abelian_so2",
    "ablate_spin4_all",
    "ablate_spin4_dual_fiber",
    "ablate_spin4_gauge_rope",
    "ablate_spin4_dual_gauge_rope",
)

ALL_ARCHS = V7_ARCHS + (
    "holonomy_v62",
    "holonomy_v62_core",
    "holonomy_v6",
    "holonomy_v6_pure",
    "holonomy_full",
    "holonomy_pure",
    "deltanet_hybrid",
    "mamba_hybrid",
    "llama_rope",
    "deltanet",
    "mamba_ssm",
) + ABLATION_ARCHS


@dataclass
class ModelConfig:
    arch: str = "holonomy_full"
    vocab_size: int = 50304
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 12
    d_k: int = 16                    # 16 = 4 coupled Spin(4) blocks per head
    d_v: int = 48                    # 12 * 48 = 576 value channels, 16x48=3KB fits 100% in GPU registers!
    d_ff: int = 1792                 # V3 reclaimed FFN width (up from V2's starved 1344!)
    chunk_size: int = 32
    wilson_chunk: int = 32
    dual_fiber: bool = True          # V3: 50% Static Memory Fiber + 50% Sparse-Gated Holonomy Fiber
    use_wilson_curvature: bool = True
    use_state_feedback: bool = True
    n_think_steps: int = 3           # Train with K=3 contractive steps; extrapolate to K=6..8 at test time!
    target_think_steps: float = 1.85 # Non-collapsing quadratic target budget
    hybrid_attn_every: int = 4
    hybrid_window_size: int | None = 512
    use_checkpoint: bool = False
    # V4 / V4.5 Architectural Breakthroughs (default False for 100% strict=True V3/V3.5/V4 checkpoint compat!)
    use_mera_pyramid: bool = False              # Multi-scale MERA-Holonomy Renormalization Pyramid (16 -> 64 -> 128)
    mera_scales: tuple[int, ...] = (16, 64, 128)
    recurrent_core: bool = False                # Weight-tied Sequence-Mixing Recurrent Gauge+FFN System-2 Core
    non_bypassable_core: bool = False           # V4.5 Huginn-style non-bypassable Prelude - Core^K - Coda!
    core_n_layers: int = 1                      # Number of consecutive Gauge layers inside the recurrent Core (2 in V4.5!)
    use_fiber_router: bool = False              # Content-adaptive Dual-Fiber output router + persistent static head
    # V6 First-Principles Minimalism & Unification (default V5 values for 100% strict=True V3-V5 compat!)
    v6_variational_core: bool = False           # Zero-magic-number Robbins-Monro fixed-point Core (0 ponder_loss!)
    use_gauge_rope: bool = False                # 0-param Atlas-inspired Relative Holonomy SWA (Spin(4) + 1D RoPE)
    dual_fiber_swa: bool = False                # V6.2 Unified Dual-Fiber SWA (50% pure 1D RoPE + 50% Gauge-RoPE!)
    use_macro_gate: bool = True                 # False in V6: removes redundant macro_gate_proj
    macro_rank_override: int = 0                # >0 in V6: lean Wilson curvature radar rank
    wide_rot_spectrum: bool = False             # True in V6: unified full-head flat->agile Spin(4) spectrum
    gauge_rank: int = 0                         # >0 in V6: low-rank Lie-algebra connection factorization (reclaims FFN!)
    # V7-Continuous Closed-Loop State-Dependent Holonomy (default 'none' for 100% V3-V6.2 strict=True compat!)
    closed_loop_mode: str = "none"              # 'none' (Arch A) | 'frame_free_b' (Arch B) | 'closed_loop_c' (Arch C)
    closed_loop_gamma_init: float = 0.05        # 0.0 recovers the shared-weight, width-matched open-loop model.

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mera_scales"] = list(self.mera_scales)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "mera_scales" in valid and isinstance(valid["mera_scales"], list):
            valid["mera_scales"] = tuple(int(x) for x in valid["mera_scales"])
        return cls(**valid)


def _round64(n: float) -> int:
    return max(64, int(round(n / 64.0)) * 64)


def get_preset_config(
    arch: str,
    preset: str,
    vocab_size: int = 50304,
    use_checkpoint: bool = False,
    n_think_steps: int | None = None,
    match_params: bool = True,
) -> ModelConfig:
    """V3 Presets with reclaimed FFN capacity and automatic meta-device parameter parity (~1% tolerance)."""
    if arch not in ALL_ARCHS:
        raise ValueError(f"Unknown arch '{arch}', choose from {ALL_ARCHS}")

    base_dims = {
        "nano":   dict(d_model=128,  n_layers=4,  n_heads=4,  d_k=16, d_v=32, d_ff=384,  chunk_size=16, wilson_chunk=16),
        "tiny":   dict(d_model=256,  n_layers=6,  n_heads=8,  d_k=16, d_v=32, d_ff=768,  chunk_size=32, wilson_chunk=32),
        "small":  dict(d_model=512,  n_layers=8,  n_heads=12, d_k=16, d_v=48, d_ff=1792, chunk_size=32, wilson_chunk=32),
        "base":   dict(d_model=768,  n_layers=12, n_heads=16, d_k=16, d_v=48, d_ff=2432, chunk_size=32, wilson_chunk=32),
        "medium": dict(d_model=1024, n_layers=20, n_heads=24, d_k=16, d_v=48, d_ff=3200, chunk_size=32, wilson_chunk=32),
    }
    if preset not in base_dims:
        raise ValueError(f"Unknown preset '{preset}', choose from {list(base_dims)}")

    dims = dict(base_dims[preset])

    def _make(a: str, d_ff_val: int) -> ModelConfig:
        d = dict(dims, d_ff=d_ff_val)
        m_scales = (8, 16, 32) if preset in ("nano", "tiny") else (16, 64, 128)
        v6_scales = (8, 16, 32) if preset in ("nano", "tiny") else (32, 64, 128)
        v6_grank = 0 if preset in ("nano", "tiny") else (64 if preset == "small" else 96)
        v6_mrank = min(32, max(16, dims["d_model"] // 16))
        c_layers = 2 if dims["n_layers"] >= 6 else 1
        # V6.1 Single-Factor Scientific Discrimination Architectures (Reviewer 3.3 & 10.2!):
        # ALL share 100% IDENTICAL K=1 depth, alpha_bias=1.5..7.5, SWA(512) every 4L, 0 Wilson/Core/gadgets!
        if a == "ablate_deltanet":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=False, use_wilson_curvature=False, use_state_feedback=False,
                use_macro_gate=False, use_fiber_router=False, n_think_steps=0,
                hybrid_attn_every=4, hybrid_window_size=512, **d,
            )
        if a == "ablate_dual_key":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=False, use_wilson_curvature=False, use_state_feedback=False,
                use_macro_gate=False, use_fiber_router=False, n_think_steps=0,
                hybrid_attn_every=4, hybrid_window_size=512, **d,
            )
        if a == "ablate_abelian_so2":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=False, wide_rot_spectrum=True, gauge_rank=0,
                use_wilson_curvature=False, use_state_feedback=False,
                use_macro_gate=False, use_fiber_router=False, n_think_steps=0,
                hybrid_attn_every=4, hybrid_window_size=512, **d,
            )
        if a == "ablate_spin4_all":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=False, wide_rot_spectrum=True, gauge_rank=v6_grank,
                use_wilson_curvature=False, use_state_feedback=False,
                use_macro_gate=False, use_fiber_router=False, n_think_steps=0,
                hybrid_attn_every=4, hybrid_window_size=512, **d,
            )
        if a == "ablate_spin4_dual_fiber":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=True, wide_rot_spectrum=False, gauge_rank=0,
                use_wilson_curvature=False, use_state_feedback=False,
                use_macro_gate=False, use_fiber_router=False, n_think_steps=0,
                hybrid_attn_every=4, hybrid_window_size=512, **d,
            )
        if a == "ablate_spin4_gauge_rope":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=True, wide_rot_spectrum=False, gauge_rank=0,
                use_wilson_curvature=False, use_state_feedback=False,
                use_macro_gate=False, use_fiber_router=False, n_think_steps=0,
                use_gauge_rope=True, dual_fiber_swa=False, hybrid_attn_every=4, hybrid_window_size=512, **d,
            )
        if a == "ablate_spin4_dual_gauge_rope":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=True, wide_rot_spectrum=False, gauge_rank=0,
                use_wilson_curvature=False, use_state_feedback=False,
                use_macro_gate=False, use_fiber_router=False, n_think_steps=0,
                use_gauge_rope=True, dual_fiber_swa=True, hybrid_attn_every=4, hybrid_window_size=512, **d,
            )
        if a in ("v7_open_a", "v7_framefree_b", "v7_closed_c", "v7_closed_c_g0"):
            # V7-Continuous A/B/C uses the same FFN width in each arm. Stock
            # holonomy_v62 may select a different width through parameter matching.
            #   - v7_open_a      : Arch A (width-matched open-loop baseline)
            #   - v7_framefree_b : Arch B (Param-matched frame-free negative control z_t = u^T p)
            #   - v7_closed_c    : Arch C (True closed-loop z_t = u^T C_{t-1} p, gamma_0 = 0.05)
            #   - v7_closed_c_g0 : Arch C0 (True closed-loop with exact gamma_0 = 0.0 init ablation)
            cl_map = {
                "v7_open_a": ("none", 0.0),
                "v7_framefree_b": ("frame_free_b", 0.05),
                "v7_closed_c": ("closed_loop_c", 0.05),
                "v7_closed_c_g0": ("closed_loop_c", 0.0),
            }
            cl_mode, cl_g0 = cl_map[a]
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=True, wide_rot_spectrum=False, gauge_rank=0,
                use_wilson_curvature=False, use_state_feedback=False,
                use_macro_gate=False, use_fiber_router=False, n_think_steps=0,
                use_gauge_rope=True, dual_fiber_swa=True,
                hybrid_attn_every=4, hybrid_window_size=512,
                closed_loop_mode=cl_mode, closed_loop_gamma_init=cl_g0, **d,
            )
        if a == "holonomy_v62":
            # V6.2 Minimalist Unified Dual-Fiber Flagship (Zero auxiliary losses, ~94% DeltaNet speed!):
            #   - Linear Memory: 50% Flat Euclidean (R_t = I) + 50% Curved Non-Abelian Spin(4)^4
            #   - Local SWA    : 50% Flat Pure 1D RoPE        + 50% Curved Inverse-Frame Gauge-RoPE
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=True, wide_rot_spectrum=False, gauge_rank=0,
                use_wilson_curvature=False, use_state_feedback=False,
                use_macro_gate=False, use_fiber_router=False, n_think_steps=0,
                use_gauge_rope=True, dual_fiber_swa=True,
                hybrid_attn_every=4, hybrid_window_size=512, **d,
            )
        if a == "holonomy_v62_core":
            # V6.2 Unified Dual-Fiber + Zero-Ponder Robbins-Monro Recurrent Core (K=3 single-factor probe!)
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=True, wide_rot_spectrum=False, gauge_rank=0,
                use_wilson_curvature=False, use_state_feedback=False,
                use_macro_gate=False, use_fiber_router=False,
                n_think_steps=n_think_steps if n_think_steps is not None else 3,
                target_think_steps=0.0,
                use_gauge_rope=True, dual_fiber_swa=True,
                hybrid_attn_every=4, hybrid_window_size=512,
                recurrent_core=True, non_bypassable_core=True, v6_variational_core=True,
                core_n_layers=c_layers, **d,
            )
        if a in ("holonomy_v6", "holonomy_v6_pure"):
            is_hyb = a == "holonomy_v6"
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=False, wide_rot_spectrum=True, gauge_rank=v6_grank,
                use_wilson_curvature=True, use_macro_gate=False, macro_rank_override=v6_mrank,
                use_state_feedback=False, use_fiber_router=False,
                n_think_steps=n_think_steps if n_think_steps is not None else 3,
                target_think_steps=0.0,
                hybrid_attn_every=4 if is_hyb else 0,
                hybrid_window_size=512 if is_hyb else None,
                use_gauge_rope=is_hyb,
                use_mera_pyramid=True, mera_scales=v6_scales,
                recurrent_core=True, non_bypassable_core=True, v6_variational_core=True,
                core_n_layers=c_layers, **d,
            )
        if a == "holonomy_full":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=True, use_wilson_curvature=True, use_state_feedback=True,
                n_think_steps=n_think_steps if n_think_steps is not None else 3,
                target_think_steps=1.85,
                hybrid_attn_every=4, hybrid_window_size=512,
                use_mera_pyramid=True, mera_scales=m_scales,
                recurrent_core=True, non_bypassable_core=True, core_n_layers=c_layers,
                use_fiber_router=True, **d,
            )
        if a == "holonomy_pure":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=True, use_wilson_curvature=True, use_state_feedback=True,
                n_think_steps=n_think_steps if n_think_steps is not None else 3,
                target_think_steps=1.85,
                hybrid_attn_every=0, hybrid_window_size=None,
                use_mera_pyramid=True, mera_scales=m_scales,
                recurrent_core=True, non_bypassable_core=True, core_n_layers=c_layers,
                use_fiber_router=True, **d,
            )
        if a == "deltanet_hybrid":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=False, use_wilson_curvature=False, use_state_feedback=False,
                n_think_steps=0, hybrid_attn_every=4, hybrid_window_size=512, **d,
            )
        if a == "mamba_hybrid":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=False, use_wilson_curvature=False, use_state_feedback=False,
                n_think_steps=0, hybrid_attn_every=4, hybrid_window_size=512, **d,
            )
        if a == "deltanet":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=False, use_wilson_curvature=False, use_state_feedback=False,
                n_think_steps=0, hybrid_attn_every=0, hybrid_window_size=None, **d,
            )
        if a == "mamba_ssm":
            return ModelConfig(
                arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
                dual_fiber=False, use_wilson_curvature=False, use_state_feedback=False,
                n_think_steps=0, hybrid_attn_every=0, hybrid_window_size=None, **d,
            )
        # llama_rope
        return ModelConfig(
            arch=a, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
            dual_fiber=False, use_wilson_curvature=False, use_state_feedback=False,
            n_think_steps=0, hybrid_attn_every=1, hybrid_window_size=None, **d,
        )

    cfg = _make(arch, dims["d_ff"])
    if match_params and arch not in ("holonomy_full", "holonomy_pure", "ablate_spin4_dual_fiber"):
        if arch in V7_ARCHS:
            # Keep Arch A / B / C at the EXACT same d_ff (Arch B and Arch C are 100% bit-identical param count!)
            ref_arch = "holonomy_full"
            with torch.device("meta"):
                target_p = HolonomyLM(_make(ref_arch, dims["d_ff"])).num_parameters()
                cur_p = HolonomyLM(_make("v7_closed_c", dims["d_ff"])).num_parameters()
            diff = target_p - cur_p
            if abs(diff) > 0:
                delta_dff = diff / (3.0 * dims["n_layers"] * dims["d_model"])
                matched_dff = _round64(dims["d_ff"] + delta_dff)
                cfg = _make(arch, matched_dff)
            return cfg
        ref_arch = "ablate_spin4_dual_fiber" if arch in ABLATION_ARCHS else "holonomy_full"
        with torch.device("meta"):
            target_p = HolonomyLM(_make(ref_arch, dims["d_ff"])).num_parameters()
            cur_p = HolonomyLM(cfg).num_parameters()
        diff = target_p - cur_p
        if abs(diff) > 0:
            delta_dff = diff / (3.0 * dims["n_layers"] * dims["d_model"])
            matched_dff = _round64(dims["d_ff"] + delta_dff)
            cfg = _make(arch, matched_dff)

    return cfg


class _UnifiedLayer(nn.Module):
    def __init__(
        self,
        layer_type: Literal["gauge", "attn"],
        d_model: int,
        d_ff: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        mixer_mode: MixerMode = "holonomy_o4",
        chunk_size: int = 32,
        wilson_chunk: int = 32,
        use_wilson: bool = True,
        use_feedback: bool = True,
        dual_fiber: bool = True,
        use_fiber_router: bool = False,
        use_macro_gate: bool = True,
        macro_rank_override: int = 0,
        wide_rot_spectrum: bool = False,
        gauge_rank: int = 0,
        use_gauge_rope: bool = False,
        dual_fiber_swa: bool = False,
        window_size: int | None = None,
        closed_loop_mode: ClosedLoopMode = "none",
        closed_loop_gamma_init: float = 0.05,
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.norm1 = RMSNorm(d_model)
        if layer_type == "attn":
            attn_heads = max(2, d_model // 64)
            while d_model % attn_heads != 0 or (d_model // attn_heads) % 2 != 0:
                attn_heads -= 1
            self.mixer = CausalAttentionMixer(
                d_model=d_model,
                n_heads=attn_heads,
                window_size=window_size,
                use_gauge_rope=use_gauge_rope,
                dual_fiber_swa=dual_fiber_swa,
            )
        else:
            self.mixer = NonAbelianGaugeMixer(
                d_model=d_model,
                n_heads=n_heads,
                d_k=d_k,
                d_v=d_v,
                mode=mixer_mode,
                chunk_size=chunk_size,
                use_wilson_curvature=use_wilson,
                wilson_chunk=wilson_chunk,
                use_state_feedback=use_feedback,
                dual_fiber=dual_fiber,
                use_fiber_router=use_fiber_router,
                use_macro_gate=use_macro_gate,
                macro_rank_override=macro_rank_override,
                wide_rot_spectrum=wide_rot_spectrum,
                gauge_rank=gauge_rank,
                closed_loop_mode=closed_loop_mode,
                closed_loop_gamma_init=closed_loop_gamma_init,
            )
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cache=None,
        return_aux: bool = False,
        gauge_frame_step: tuple[torch.Tensor, torch.Tensor] | None = None,
        gauge_frame_cum: tuple[torch.Tensor, torch.Tensor] | None = None,
        valid_mask: torch.Tensor | None = None,
        cl_intervention: dict | None = None,
        compact_cache: bool = False,
    ):
        if self.layer_type == "attn":
            m_out, new_cache = self.mixer(
                self.norm1(x),
                cache=cache,
                gauge_frame_step=gauge_frame_step,
                gauge_frame_cum=gauge_frame_cum,
                compact_cache=compact_cache,
            )
            aux = {
                "wilson_loss": x.new_tensor(0.0, dtype=torch.float32),
                "kappa_tokens": x.new_zeros(x.shape[0], x.shape[1], dtype=torch.float32),
                "rot_gate_mean": 0.0,
            }
        else:
            m_out, new_cache, aux = self.mixer(
                self.norm1(x),
                cache=cache,
                return_aux=return_aux,
                valid_mask=valid_mask,
                cl_intervention=cl_intervention,
                compact_cache=compact_cache,
            )
        x = x + m_out
        x = x + self.ffn(self.norm2(x))
        return x, new_cache, aux


class HolonomyLM(nn.Module):
    """V3 Unified Foundation Language Model (Dual-Fiber O(16) + Zero-Tax Weight-Tied Thinking)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)

        mixer_mode_map: dict[str, MixerMode] = {
            "v7_open_a": "holonomy_o4",
            "v7_framefree_b": "holonomy_o4",
            "v7_closed_c": "holonomy_o4",
            "v7_closed_c_g0": "holonomy_o4",
            "holonomy_v62": "holonomy_o4",
            "holonomy_v62_core": "holonomy_o4",
            "holonomy_v6": "holonomy_o4",
            "holonomy_v6_pure": "holonomy_o4",
            "holonomy_full": "holonomy_o4",
            "holonomy_pure": "holonomy_o4",
            "deltanet_hybrid": "deltanet",
            "deltanet": "deltanet",
            "mamba_hybrid": "mamba_ssm",
            "mamba_ssm": "mamba_ssm",
            "llama_rope": "holonomy_o4",
            "ablate_deltanet": "deltanet",
            "ablate_dual_key": "dual_key_deltanet",
            "ablate_abelian_so2": "abelian_so2",
            "ablate_spin4_all": "holonomy_o4",
            "ablate_spin4_dual_fiber": "holonomy_o4",
            "ablate_spin4_gauge_rope": "holonomy_o4",
            "ablate_spin4_dual_gauge_rope": "holonomy_o4",
        }
        m_mode = mixer_mode_map[cfg.arch]

        layers = []
        self.layer_mera_stratum: list[int] = []
        n_scales = max(len(cfg.mera_scales), 1)
        is_attn_flags = [
            (cfg.arch == "llama_rope") or (cfg.hybrid_attn_every > 0 and ((i + 1) % cfg.hybrid_attn_every == 0))
            for i in range(cfg.n_layers)
        ]
        n_gauge_layers = max(sum(1 for f in is_attn_flags if not f), 1)
        gauge_rank = 0
        for idx in range(cfg.n_layers):
            is_attn = is_attn_flags[idx]
            if is_attn:
                stratum = min(n_scales - 1, (idx * n_scales) // max(cfg.n_layers, 1))
            else:
                stratum = min(n_scales - 1, (gauge_rank * n_scales) // n_gauge_layers)
                gauge_rank += 1
            self.layer_mera_stratum.append(stratum)
            layer_wc = int(cfg.mera_scales[stratum]) if (cfg.use_mera_pyramid and cfg.use_wilson_curvature) else cfg.wilson_chunk
            next_is_gr_attn = (
                (not is_attn)
                and cfg.use_gauge_rope
                and (idx + 1 < cfg.n_layers)
                and is_attn_flags[idx + 1]
            )
            layer_cl_mode: ClosedLoopMode = cfg.closed_loop_mode if next_is_gr_attn else "none"  # type: ignore[assignment]
            layers.append(
                _UnifiedLayer(
                    layer_type="attn" if is_attn else "gauge",
                    d_model=cfg.d_model,
                    d_ff=cfg.d_ff,
                    n_heads=cfg.n_heads,
                    d_k=cfg.d_k,
                    d_v=cfg.d_v,
                    mixer_mode=m_mode,
                    chunk_size=cfg.chunk_size,
                    wilson_chunk=layer_wc,
                    use_wilson=cfg.use_wilson_curvature,
                    use_feedback=cfg.use_state_feedback,
                    dual_fiber=cfg.dual_fiber,
                    use_fiber_router=cfg.use_fiber_router,
                    use_macro_gate=cfg.use_macro_gate,
                    macro_rank_override=cfg.macro_rank_override,
                    wide_rot_spectrum=cfg.wide_rot_spectrum,
                    gauge_rank=cfg.gauge_rank,
                    use_gauge_rope=cfg.use_gauge_rope,
                    dual_fiber_swa=cfg.dual_fiber_swa,
                    window_size=None if cfg.arch == "llama_rope" else cfg.hybrid_window_size,
                    closed_loop_mode=layer_cl_mode,
                    closed_loop_gamma_init=cfg.closed_loop_gamma_init,
                )
            )
        self.layers = nn.ModuleList(layers)

        # V4 Multi-Scale MERA Curvature Spectrum EMA Buffers (only registered when use_mera_pyramid=True!)
        if cfg.use_mera_pyramid and cfg.use_wilson_curvature:
            self.register_buffer("mera_ema_mean", torch.full((n_scales,), -3.0, dtype=torch.float32))
            self.register_buffer("mera_ema_std", torch.full((n_scales,), 0.5, dtype=torch.float32))
            self.register_buffer("mera_ema_steps", torch.zeros(n_scales, dtype=torch.long))

        # Select contiguous midpoint Gauge layers for the Recurrent Reasoning Core
        def _select_core_indices(target_len: int) -> list[int]:
            n_l = len(self.layers)
            mid = 0.5 * (n_l - 1)
            for want in (max(1, target_len), 1):
                cands = []
                for start in range(1, max(2, n_l - want)):
                    span = list(range(start, start + want))
                    if span[-1] < n_l - 1 and all(self.layers[i].layer_type == "gauge" for i in span):
                        center = 0.5 * (span[0] + span[-1])
                        cands.append((abs(center - mid), span))
                if cands:
                    cands.sort(key=lambda t: t[0])
                    return cands[0][1]
            # Fallback for tiny configs
            for i in range(n_l):
                if self.layers[i].layer_type == "gauge":
                    return [i]
            return [n_l // 2 - 1]

        if cfg.recurrent_core and cfg.non_bypassable_core:
            self.core_indices: list[int] = _select_core_indices(cfg.core_n_layers)
            self.think_idx = self.core_indices[0]
        else:
            think_idx = cfg.n_layers // 2 - 1
            if cfg.recurrent_core and self.layers[think_idx].layer_type != "gauge":
                if think_idx + 1 < cfg.n_layers and self.layers[think_idx + 1].layer_type == "gauge":
                    think_idx = think_idx + 1
                elif think_idx - 1 >= 0 and self.layers[think_idx - 1].layer_type == "gauge":
                    think_idx = think_idx - 1
            self.think_idx = think_idx
            self.core_indices = [think_idx]

        if cfg.n_think_steps > 0:
            n_proto = min(64, max(16, cfg.d_model // 8))
            if cfg.v6_variational_core and self.layers[self.think_idx].layer_type == "gauge":
                # V6 First-Principles Variational Fixed-Point Gauge Core (Zero magic numbers / zero ponder_loss!)
                self.eq_block = VariationalGaugeCoreBlock(
                    d_model=cfg.d_model,
                    n_think_steps=cfg.n_think_steps,
                )
            elif cfg.recurrent_core and cfg.non_bypassable_core and self.layers[self.think_idx].layer_type == "gauge":
                # V4.5 Non-Bypassable Huginn-Style Multi-Layer Recurrent Gauge Core!
                self.eq_block = NonBypassableGaugeCoreBlock(
                    d_model=cfg.d_model,
                    n_prototypes=n_proto,
                    n_think_steps=cfg.n_think_steps,
                    target_gate=0.65,
                )
            elif cfg.recurrent_core and self.layers[self.think_idx].layer_type == "gauge":
                # V4 1-Layer Sequence-Mixing Recurrent Core (V4 checkpoint compat!)
                self.eq_block = RecurrentGaugeCoreBlock(
                    d_model=cfg.d_model,
                    n_prototypes=n_proto,
                    n_think_steps=cfg.n_think_steps,
                    target_gate=0.62,
                )
            else:
                # V3 Zero-Tax Weight-Tied FFN Equilibrium Block (100% V3/V3.5 checkpoint compat!)
                self.eq_block = CurvatureGuidedEquilibriumBlock(
                    d_model=cfg.d_model,
                    d_ff=0,
                    n_prototypes=n_proto,
                    n_think_steps=cfg.n_think_steps,
                    target_think_steps=cfg.target_think_steps,
                    use_external_ffn=True,
                )
        else:
            self.eq_block = None

        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # Standard residual init followed by exact restoration of near-identity gauge/macro/gate/router inits!
        self.apply(self._init_weights)
        res_std = 0.02 / math.sqrt(2.0 * max(cfg.n_layers, 1))
        for lyr in self.layers:
            if lyr.layer_type == "attn":
                nn.init.normal_(lyr.mixer.o_proj.weight, mean=0.0, std=res_std)
            else:
                nn.init.normal_(lyr.mixer.out_proj.weight, mean=0.0, std=res_std)
                lyr.mixer._init_alpha_bias()
                lyr.mixer._init_gauge_weights()
                lyr.mixer._init_closed_loop_weights()
                lyr.mixer._init_macro_weights()
                lyr.mixer._init_fiber_router()
                if lyr.mixer.fb_weight is not None:
                    nn.init.zeros_(lyr.mixer.fb_weight)
            nn.init.normal_(lyr.ffn.w3.weight, mean=0.0, std=res_std)

        if self.eq_block is not None:
            if isinstance(self.eq_block, VariationalGaugeCoreBlock):
                self.eq_block._init_adapter()
            else:
                nn.init.zeros_(self.eq_block.halt_proj.weight)
                if isinstance(self.eq_block, NonBypassableGaugeCoreBlock):
                    nn.init.constant_(self.eq_block.halt_proj.bias, 0.62)
                    self.eq_block._init_adapter()
                elif isinstance(self.eq_block, RecurrentGaugeCoreBlock):
                    nn.init.constant_(self.eq_block.halt_proj.bias, 0.45)
                else:
                    nn.init.constant_(self.eq_block.halt_proj.bias, -0.35)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        wilson_weight: float = 0.01,
        ponder_weight: float = 0.05,
        caches: list | None = None,
        return_aux: bool = False,
        think_steps_override: int | None = None,
        pad_token_id: int | None = None,
        cl_intervention: dict | None = None,
        use_cache: bool = False,
    ) -> dict:
        # return_aux retains the original API. Inference can request just the
        # compact cache, without capturing a frame trace or running probes.
        want_cache = use_cache or return_aux or caches is not None
        use_checkpoint = self.cfg.use_checkpoint and not want_cache
        valid_mask = (input_ids != pad_token_id) if pad_token_id is not None else None
        x = self.tok_emb(input_ids)
        new_caches = []
        wilson_losses = []
        kappa_maps = []
        upstream_kappa_maps = []
        upstream_curv_fields = []
        n_scales = max(len(self.cfg.mera_scales), 1)
        mera_stratum_maps: list[list[torch.Tensor]] = [[] for _ in range(n_scales)]
        mera_stratum_tokens: list[list[torch.Tensor]] = [[] for _ in range(n_scales)]
        rot_gates = []
        cl_prev_frames_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        v7_geom_stats_by_layer: dict[int, dict[str, float]] = {}
        ponder_loss = x.new_tensor(0.0, dtype=torch.float32)
        think_stats = {"think_depth_mean": 0.0, "think_depth_high_curv": 0.0, "think_depth_low_curv": 0.0}
        is_v6_core = isinstance(self.eq_block, VariationalGaugeCoreBlock)
        is_v45_core = isinstance(self.eq_block, NonBypassableGaugeCoreBlock)
        is_multi_core = is_v6_core or is_v45_core
        is_v4_core = isinstance(self.eq_block, RecurrentGaugeCoreBlock)
        core_skip_set = set(self.core_indices[1:]) if is_multi_core else set()
        last_gauge_step: tuple[torch.Tensor, torch.Tensor] | None = None
        last_gauge_frame_cum: tuple[torch.Tensor, torch.Tensor] | None = None

        for idx, lyr in enumerate(self.layers):
            if idx in core_skip_set:
                # Already executed inside Multi-Layer Recurrent Core at idx == self.core_indices[0]; keep cache aligned!
                new_caches.append(None)
                continue

            layer_cache = caches[idx] if caches is not None else None
            stratum = self.layer_mera_stratum[idx]

            # V4.5/V5/V6 Multi-Layer Prelude - Core^K - Coda System-2 Reasoning Core!
            if is_multi_core and idx == self.think_idx:
                curv_field = (
                    torch.stack(upstream_curv_fields, dim=0).mean(dim=0)
                    if upstream_curv_fields
                    else None
                )
                core_lyrs = [self.layers[ci] for ci in self.core_indices]
                core_kwargs: dict = {
                    "core_layers": core_lyrs,
                    "curv_field": curv_field,
                    "cache": layer_cache,
                    "return_aux": return_aux,
                    "n_steps_override": think_steps_override,
                    "use_checkpoint": use_checkpoint,
                    "valid_mask": valid_mask,
                }
                if is_v6_core:
                    next_after_core = self.core_indices[-1] + 1
                    core_kwargs["need_gauge_step"] = bool(
                        self.cfg.use_gauge_rope
                        and next_after_core < len(self.layers)
                        and self.layers[next_after_core].layer_type == "attn"
                    )
                x, nc, eq_stats = self.eq_block(x, **core_kwargs)
                new_caches.append(nc)
                ponder_loss = eq_stats["ponder_loss"]
                if "gauge_step" in eq_stats:
                    last_gauge_step = eq_stats["gauge_step"]
                think_stats = {
                    "think_depth_mean": eq_stats["think_depth_mean"],
                    "think_depth_high_curv": eq_stats["think_depth_high_curv"],
                    "think_depth_low_curv": eq_stats["think_depth_low_curv"],
                }
                if eq_stats.get("rot_gate_mean", 0.0) > 0.0:
                    rot_gates.append(eq_stats["rot_gate_mean"])
                if self.cfg.use_wilson_curvature:
                    wilson_losses.append(eq_stats["wilson_loss"])
                    core_strata = {self.layer_mera_stratum[ci] for ci in self.core_indices}
                    if "kappa_tokens" in eq_stats:
                        for cs in core_strata:
                            mera_stratum_tokens[cs].append(eq_stats["kappa_tokens"])
                    if return_aux and "kappa_map" in eq_stats and eq_stats["kappa_map"].numel() > 0:
                        km = eq_stats["kappa_map"]
                        kappa_maps.append(km)
                        upstream_kappa_maps.append(km)
                        for cs in core_strata:
                            mera_stratum_maps[cs].append(km)
                continue

            # V4 1-Layer Sequence-Mixing Recurrent-Depth System-2 Core (V4 checkpoint compat!)
            if is_v4_core and idx == self.think_idx:
                curv_field = (
                    torch.stack(upstream_curv_fields, dim=0).mean(dim=0)
                    if upstream_curv_fields
                    else None
                )
                x, nc, eq_stats = self.eq_block(
                    x,
                    core_layer=lyr,
                    curv_field=curv_field,
                    cache=layer_cache,
                    return_aux=return_aux,
                    n_steps_override=think_steps_override,
                    use_checkpoint=use_checkpoint,
                )
                new_caches.append(nc)
                ponder_loss = eq_stats["ponder_loss"]
                think_stats = {
                    "think_depth_mean": eq_stats["think_depth_mean"],
                    "think_depth_high_curv": eq_stats["think_depth_high_curv"],
                    "think_depth_low_curv": eq_stats["think_depth_low_curv"],
                }
                if eq_stats.get("rot_gate_mean", 0.0) > 0.0:
                    rot_gates.append(eq_stats["rot_gate_mean"])
                if self.cfg.use_wilson_curvature:
                    wilson_losses.append(eq_stats["wilson_loss"])
                    if "kappa_tokens" in eq_stats:
                        mera_stratum_tokens[stratum].append(eq_stats["kappa_tokens"])
                    if return_aux and "kappa_map" in eq_stats and eq_stats["kappa_map"].numel() > 0:
                        km = eq_stats["kappa_map"]
                        kappa_maps.append(km)
                        upstream_kappa_maps.append(km)
                        mera_stratum_maps[stratum].append(km)
                continue

            if use_checkpoint and self.training and cl_intervention is None:
                next_is_attn = bool(
                    self.cfg.use_gauge_rope
                    and (idx + 1 < len(self.layers))
                    and (self.layers[idx + 1].layer_type == "attn")
                )
                if lyr.layer_type == "attn" and self.cfg.use_gauge_rope and last_gauge_frame_cum is not None:
                    cL_in, cR_in = last_gauge_frame_cum
                    def _run_attn_cum(inp, cL_s, cR_s, _l=lyr):
                        out, _, _ = _l(inp, cache=None, return_aux=False, gauge_frame_cum=(cL_s, cR_s))
                        return out
                    x = checkpoint(_run_attn_cum, x, cL_in, cR_in, use_reentrant=False)
                    new_caches.append(None)
                elif lyr.layer_type == "attn" and self.cfg.use_gauge_rope and last_gauge_step is not None:
                    qL_in, qR_in = last_gauge_step
                    def _run_attn(inp, qL_s, qR_s, _l=lyr):
                        out, _, _ = _l(inp, cache=None, return_aux=False, gauge_frame_step=(qL_s, qR_s))
                        return out
                    x = checkpoint(_run_attn, x, qL_in, qR_in, use_reentrant=False)
                    new_caches.append(None)
                elif lyr.layer_type == "gauge" and next_is_attn:
                    if getattr(lyr.mixer, "closed_loop_mode", "none") == "closed_loop_c":
                        def _run_lyr_cl(inp, _l=lyr):
                            out, _, aux_d = _l(inp, cache=None, return_aux=False, valid_mask=valid_mask)
                            cL_s, cR_s = aux_d["gauge_frame_cum"]
                            return out, aux_d["wilson_loss"], aux_d["kappa_tokens"], cL_s, cR_s
                        x, w_l, k_tok, cL_out, cR_out = checkpoint(_run_lyr_cl, x, use_reentrant=False)
                        last_gauge_frame_cum = (cL_out, cR_out)
                        last_gauge_step = None
                    else:
                        def _run_lyr_gs(inp, _l=lyr):
                            out, _, aux_d = _l(inp, cache=None, return_aux=False, valid_mask=valid_mask)
                            qL_s, qR_s = aux_d["gauge_step"]
                            return out, aux_d["wilson_loss"], aux_d["kappa_tokens"], qL_s, qR_s
                        x, w_l, k_tok, qL_out, qR_out = checkpoint(_run_lyr_gs, x, use_reentrant=False)
                        last_gauge_step = (qL_out, qR_out)
                        last_gauge_frame_cum = None
                    new_caches.append(None)
                    if self.cfg.use_wilson_curvature:
                        wilson_losses.append(w_l)
                        mera_stratum_tokens[stratum].append(k_tok)
                        if idx <= self.think_idx:
                            upstream_curv_fields.append(k_tok)
                else:
                    def _run_lyr(inp, _l=lyr):
                        out, _, aux_d = _l(inp, cache=None, return_aux=False, valid_mask=valid_mask)
                        return out, aux_d["wilson_loss"], aux_d["kappa_tokens"]
                    x, w_l, k_tok = checkpoint(_run_lyr, x, use_reentrant=False)
                    new_caches.append(None)
                    if lyr.layer_type == "gauge" and self.cfg.use_wilson_curvature:
                        wilson_losses.append(w_l)
                        mera_stratum_tokens[stratum].append(k_tok)
                        if idx <= self.think_idx:
                            upstream_curv_fields.append(k_tok)
            else:
                gf_cum = last_gauge_frame_cum if (lyr.layer_type == "attn" and self.cfg.use_gauge_rope) else None
                gf_step = last_gauge_step if (lyr.layer_type == "attn" and self.cfg.use_gauge_rope and gf_cum is None) else None
                layer_interv = None
                if cl_intervention is not None and lyr.layer_type == "gauge":
                    layer_interv = {
                        "mode": cl_intervention.get("mode", "none"),
                        "token_mask": cl_intervention.get("token_mask"),
                    }
                    donors = cl_intervention.get("donor_frames")
                    if donors is not None and idx in donors:
                        layer_interv["donor_CL_prev"], layer_interv["donor_CR_prev"] = donors[idx]
                x, nc, aux = lyr(
                    x,
                    cache=layer_cache,
                    return_aux=return_aux,
                    gauge_frame_step=gf_step,
                    gauge_frame_cum=gf_cum,
                    valid_mask=valid_mask,
                    cl_intervention=layer_interv,
                    compact_cache=want_cache,
                )
                new_caches.append(nc)
                if lyr.layer_type == "gauge":
                    if "gauge_frame_cum" in aux:
                        last_gauge_frame_cum = aux["gauge_frame_cum"]
                        last_gauge_step = aux.get("gauge_step")
                    elif "gauge_step" in aux:
                        last_gauge_step = aux["gauge_step"]
                        last_gauge_frame_cum = None
                    if "cl_prev_frames" in aux:
                        cl_prev_frames_by_layer[idx] = aux["cl_prev_frames"]
                    if "v7_geom_stats" in aux:
                        v7_geom_stats_by_layer[idx] = aux["v7_geom_stats"]
                    if aux.get("rot_gate_mean", 0.0) > 0.0:
                        rot_gates.append(aux["rot_gate_mean"])
                    if self.cfg.use_wilson_curvature:
                        wilson_losses.append(aux["wilson_loss"])
                        mera_stratum_tokens[stratum].append(aux["kappa_tokens"])
                        if idx <= self.think_idx:
                            upstream_curv_fields.append(aux["kappa_tokens"])
                        if return_aux and "kappa_map" in aux and aux["kappa_map"].numel() > 0:
                            km = aux["kappa_map"]
                            kappa_maps.append(km)
                            mera_stratum_maps[stratum].append(km)
                            if idx <= self.think_idx:
                                upstream_kappa_maps.append(km)

            # V3 Closed-Loop Weight-Tied FFN Equilibrium Block (for V3/V3.5 checkpoint compatibility!)
            if (not is_v4_core) and (not is_multi_core) and self.eq_block is not None and idx == self.think_idx:
                curv_field = (
                    torch.stack(upstream_curv_fields, dim=0).mean(dim=0)
                    if upstream_curv_fields
                    else None
                )
                x, eq_stats = self.eq_block(
                    x,
                    curv_field=curv_field,
                    ffn_fn=self.layers[self.think_idx].ffn,
                    n_steps_override=think_steps_override,
                )
                ponder_loss = eq_stats["ponder_loss"]
                think_stats = {
                    "think_depth_mean": eq_stats["think_depth_mean"],
                    "think_depth_high_curv": eq_stats["think_depth_high_curv"],
                    "think_depth_low_curv": eq_stats["think_depth_low_curv"],
                }

        # Update strictly causal Multi-Scale MERA Curvature EMA buffers during training (frozen in eval!)
        if self.cfg.use_mera_pyramid and self.cfg.use_wilson_curvature and self.training:
            with torch.no_grad():
                for s_idx in range(n_scales):
                    if not mera_stratum_tokens[s_idx]:
                        continue
                    k_s = torch.stack(mera_stratum_tokens[s_idx], dim=0).mean(dim=0).float()
                    valid_s = k_s > 1e-7
                    if not valid_s.any():
                        continue
                    lk = torch.log(k_s[valid_s].clamp_min(1e-4))
                    bm = lk.mean()
                    bs = lk.std(unbiased=False).clamp_min(0.05) if lk.numel() > 1 else self.mera_ema_std[s_idx]
                    st_n = int(self.mera_ema_steps[s_idx].item())
                    if st_n == 0:
                        self.mera_ema_mean[s_idx].copy_(bm)
                        self.mera_ema_std[s_idx].copy_(bs)
                    else:
                        mom = 0.5 if st_n < 25 else 0.1
                        self.mera_ema_mean[s_idx].mul_(1.0 - mom).add_(bm * mom)
                        self.mera_ema_std[s_idx].mul_(1.0 - mom).add_(bs * mom)
                    self.mera_ema_steps[s_idx].add_(1)

        logits = self.lm_head(self.norm_f(x))
        wilson_mean = (
            torch.stack(wilson_losses).mean()
            if wilson_losses
            else logits.new_tensor(0.0, dtype=torch.float32)
        )

        out: dict = {
            "logits": logits,
            "wilson_loss": wilson_mean,
            "ponder_loss": ponder_loss,
            "think_steps": think_stats["think_depth_mean"],
            "think_stats": think_stats,
            "mean_rot_gate": sum(rot_gates) / max(len(rot_gates), 1) if rot_gates else 0.0,
        }
        if want_cache:
            out["caches"] = new_caches
        if cl_prev_frames_by_layer:
            out["cl_prev_frames"] = cl_prev_frames_by_layer
        if v7_geom_stats_by_layer:
            out["v7_geom_stats_by_layer"] = v7_geom_stats_by_layer
            out["v7_geom_stats"] = pool_so4_geometry(list(v7_geom_stats_by_layer.values()))

        def _align_and_mean(maps: list[torch.Tensor]) -> torch.Tensor:
            max_c = max(m.shape[1] for m in maps)
            aligned = [
                m
                if m.shape[1] == max_c
                else F.interpolate(m.unsqueeze(1).float(), size=max_c, mode="nearest").squeeze(1)
                for m in maps
            ]
            return torch.stack(aligned, dim=0).mean(dim=0)

        if return_aux and kappa_maps:
            out["kappa_map"] = _align_and_mean(kappa_maps)
        if return_aux and upstream_kappa_maps:
            out["upstream_kappa_map"] = _align_and_mean(upstream_kappa_maps)
        if return_aux and self.cfg.use_mera_pyramid and self.cfg.use_wilson_curvature:
            spec: dict[int, float] = {}
            log_vec: list[float | None] = []
            for s_idx, sc in enumerate(self.cfg.mera_scales):
                if mera_stratum_maps[s_idx]:
                    km_s = _align_and_mean(mera_stratum_maps[s_idx])
                    spec[int(sc)] = float(km_s.mean().item())
                    log_vec.append(float(torch.log(km_s.float().clamp_min(1e-4)).mean().item()))
                else:
                    log_vec.append(None)
            out["mera_kappa_spectrum"] = spec
            out["mera_log_kappa_vec"] = log_vec

        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ce_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            total_loss = ce_loss
            if self.cfg.use_wilson_curvature:
                total_loss = total_loss + wilson_weight * wilson_mean
            if self.eq_block is not None:
                total_loss = total_loss + ponder_weight * ponder_loss
            out["ce_loss"] = ce_loss
            out["loss"] = total_loss

        return out

    @torch.no_grad()
    def diagnose_v7_geometry(self, input_ids: torch.Tensor) -> dict:
        """Measure V7-Continuous geometric compatibility (||A^T u||_2 / ||A||_2), diffeo margin, & Jacobian."""
        states = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            out = self.forward(input_ids, return_aux=True)
        finally:
            for module, training in states:
                module.training = training
        return {
            "mean": out.get("v7_geom_stats", {}),
            "by_layer": out.get("v7_geom_stats_by_layer", {}),
        }

    @torch.no_grad()
    def diagnose_curvature(self, input_ids: torch.Tensor) -> dict:
        self.eval()
        out = self.forward(input_ids, return_aux=True)
        kmap = out.get("kappa_map", input_ids.new_zeros(input_ids.shape[0], 0, dtype=torch.float32))
        return {
            "chunk_curvature": kmap,
            "mean_curvature": float(kmap.mean().item()) if kmap.numel() > 0 else 0.0,
            "max_curvature": float(kmap.max().item()) if kmap.numel() > 0 else 0.0,
            "mera_spectrum": out.get("mera_kappa_spectrum", {}),
            "mean_rot_gate": float(out.get("mean_rot_gate", 0.0)),
            "think_stats": out["think_stats"],
        }

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        eos_token_id: int | None = None,
        think_steps_override: int | None = None,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        self.eval()
        out = self.forward(prompt_ids, use_cache=True, think_steps_override=think_steps_override)
        caches = out["caches"]
        next_logits = out["logits"][:, -1, :]
        del out
        generated = [prompt_ids]
        recent_tokens = prompt_ids.clone()

        for _ in range(max_new_tokens):
            logits_step = next_logits.float().clone()
            if repetition_penalty > 1.0 + 1e-6:
                window = recent_tokens[:, -64:]
                for b in range(logits_step.shape[0]):
                    uniq = window[b].unique()
                    vals = logits_step[b, uniq]
                    logits_step[b, uniq] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)

            if temperature <= 1e-5:
                next_tok = logits_step.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits_step / temperature, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                mask = cum_p - sorted_p > top_p
                sorted_p[mask] = 0.0
                sorted_p.div_(sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8))
                sampled = torch.multinomial(sorted_p, num_samples=1)
                next_tok = sorted_idx.gather(-1, sampled)

            generated.append(next_tok)
            recent_tokens = torch.cat([recent_tokens, next_tok], dim=1)
            if eos_token_id is not None and (next_tok == eos_token_id).all():
                break

            step_out = self.forward(next_tok, caches=caches, think_steps_override=think_steps_override)
            caches = step_out["caches"]
            next_logits = step_out["logits"][:, -1, :]

        return torch.cat(generated, dim=1)


def build_model(
    arch: str,
    preset: str = "small",
    vocab_size: int = 50304,
    use_checkpoint: bool = False,
    n_think_steps: int | None = None,
    match_params: bool = True,
) -> HolonomyLM:
    cfg = get_preset_config(
        arch=arch,
        preset=preset,
        vocab_size=vocab_size,
        use_checkpoint=use_checkpoint,
        n_think_steps=n_think_steps,
        match_params=match_params,
    )
    return HolonomyLM(cfg)

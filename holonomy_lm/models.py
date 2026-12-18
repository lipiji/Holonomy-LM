"""Unified Model Suite for 2x24GB GPU Base Pretraining, SFT, and Evaluation.

All 5 architectures share the EXACT same Tokenizer, RMSNorm, SwiGLU FFN, Weight Tying,
Checkpointing, DDP Interface, and Autoregressive Generation API:
  1. holonomy_full : Full Theory — Non-Abelian O(4) Gauge-Memory + Multi-Scale Wilson Curvature
                     + Inter-Chunk State Feedback + Adaptive Equilibrium Thinking + Hybrid Recall (every 4L)
  2. holonomy_pure : Pure O(T) Non-Abelian O(4) Gauge-Memory + Wilson Curvature + Equilibrium Thinking (0 Attention!)
  3. deltanet      : Gated DeltaNet baseline (Delta-Rule erasure, NO Non-Abelian SO(4) rotation)
  4. mamba_ssm     : Abelian diagonal scalar-gated linear memory twin of Mamba
  5. llama_rope    : Modern Llama-3-style Pre-RMSNorm + RoPE + SwiGLU Causal Transformer baseline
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
    EquilibriumGaugeBlock,
    MixerMode,
    NonAbelianGaugeMixer,
    RMSNorm,
    SwiGLUFFN,
)

ArchName = Literal["holonomy_full", "holonomy_pure", "deltanet", "mamba_ssm", "llama_rope"]


@dataclass
class ModelConfig:
    arch: str = "holonomy_full"
    vocab_size: int = 50304  # GPT-2 BPE (50257) + ChatML special tokens, padded to multiple of 64 for Tensor Cores!
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 24
    d_v: int = 24
    d_ff: int = 1344
    chunk_size: int = 64
    wilson_chunk: int = 32
    use_wilson_curvature: bool = True
    use_state_feedback: bool = True
    n_think_steps: int = 3
    hybrid_attn_every: int = 4       # 0 = pure linear, 4 = hybrid recall every 4th layer
    hybrid_window_size: int | None = 512
    use_checkpoint: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def get_preset_config(
    arch: str,
    preset: str,
    vocab_size: int = 50304,
    use_checkpoint: bool = False,
    n_think_steps: int | None = None,
) -> ModelConfig:
    """Presets calibrated for local CPU smoke tests and 2x24GB Dual-GPU (RTX 3090/4090) runs."""
    base_dims = {
        "nano":   dict(d_model=128,  n_layers=4,  n_heads=8,  d_v=16, d_ff=320,  chunk_size=16, wilson_chunk=16),
        "tiny":   dict(d_model=256,  n_layers=6,  n_heads=16, d_v=16, d_ff=640,  chunk_size=32, wilson_chunk=32),
        "small":  dict(d_model=512,  n_layers=8,  n_heads=24, d_v=24, d_ff=1344, chunk_size=32, wilson_chunk=32),  # ~55M params
        "base":   dict(d_model=768,  n_layers=12, n_heads=32, d_v=24, d_ff=2048, chunk_size=32, wilson_chunk=32),  # ~125-140M params
        "medium": dict(d_model=1024, n_layers=20, n_heads=32, d_v=32, d_ff=2816, chunk_size=32, wilson_chunk=32),  # ~350M params
    }
    if preset not in base_dims:
        raise ValueError(f"Unknown preset '{preset}', choose from {list(base_dims)}")

    dims = base_dims[preset]
    if arch == "holonomy_full":
        return ModelConfig(
            arch=arch, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
            use_wilson_curvature=True, use_state_feedback=True,
            n_think_steps=n_think_steps if n_think_steps is not None else 3,
            hybrid_attn_every=4, hybrid_window_size=512, **dims,
        )
    if arch == "holonomy_pure":
        return ModelConfig(
            arch=arch, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
            use_wilson_curvature=True, use_state_feedback=True,
            n_think_steps=n_think_steps if n_think_steps is not None else 3,
            hybrid_attn_every=0, hybrid_window_size=None, **dims,
        )
    if arch == "deltanet":
        return ModelConfig(
            arch=arch, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
            use_wilson_curvature=False, use_state_feedback=False,
            n_think_steps=0, hybrid_attn_every=0, hybrid_window_size=None, **dims,
        )
    if arch == "mamba_ssm":
        return ModelConfig(
            arch=arch, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
            use_wilson_curvature=False, use_state_feedback=False,
            n_think_steps=0, hybrid_attn_every=0, hybrid_window_size=None, **dims,
        )
    if arch == "llama_rope":
        return ModelConfig(
            arch=arch, vocab_size=vocab_size, use_checkpoint=use_checkpoint,
            use_wilson_curvature=False, use_state_feedback=False,
            n_think_steps=0, hybrid_attn_every=1, hybrid_window_size=None, **dims,
        )
    raise ValueError(f"Unknown arch '{arch}'")


class _UnifiedLayer(nn.Module):
    def __init__(
        self,
        layer_type: Literal["gauge", "attn"],
        d_model: int,
        d_ff: int,
        n_heads: int,
        d_v: int,
        mixer_mode: MixerMode = "holonomy_o4",
        chunk_size: int = 64,
        wilson_chunk: int = 32,
        use_wilson: bool = True,
        use_feedback: bool = True,
        window_size: int | None = None,
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.norm1 = RMSNorm(d_model)
        if layer_type == "attn":
            attn_heads = max(2, d_model // 64)
            while d_model % attn_heads != 0 or (d_model // attn_heads) % 2 != 0:
                attn_heads -= 1
            self.mixer = CausalAttentionMixer(d_model=d_model, n_heads=attn_heads, window_size=window_size)
        else:
            self.mixer = NonAbelianGaugeMixer(
                d_model=d_model,
                n_heads=n_heads,
                d_v=d_v,
                mode=mixer_mode,
                chunk_size=chunk_size,
                use_wilson_curvature=use_wilson,
                wilson_chunk=wilson_chunk,
                use_state_feedback=use_feedback,
            )
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor, cache=None, return_aux: bool = False):
        if self.layer_type == "attn":
            m_out, new_cache = self.mixer(self.norm1(x), cache=cache)
            aux = {"wilson_loss": x.new_tensor(0.0, dtype=torch.float32)}
        else:
            m_out, new_cache, aux = self.mixer(self.norm1(x), cache=cache, return_aux=return_aux)
        x = x + m_out
        x = x + self.ffn(self.norm2(x))
        return x, new_cache, aux


class HolonomyLM(nn.Module):
    """Unified Foundation Language Model supporting Holonomy Full/Pure and all 3 Baselines."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)

        mixer_mode_map: dict[str, MixerMode] = {
            "holonomy_full": "holonomy_o4",
            "holonomy_pure": "holonomy_o4",
            "deltanet": "deltanet",
            "mamba_ssm": "mamba_ssm",
            "llama_rope": "holonomy_o4",
        }
        m_mode = mixer_mode_map[cfg.arch]

        layers = []
        for idx in range(cfg.n_layers):
            is_attn = (cfg.arch == "llama_rope") or (
                cfg.hybrid_attn_every > 0 and ((idx + 1) % cfg.hybrid_attn_every == 0)
            )
            layers.append(
                _UnifiedLayer(
                    layer_type="attn" if is_attn else "gauge",
                    d_model=cfg.d_model,
                    d_ff=cfg.d_ff,
                    n_heads=cfg.n_heads,
                    d_v=cfg.d_v,
                    mixer_mode=m_mode,
                    chunk_size=cfg.chunk_size,
                    wilson_chunk=cfg.wilson_chunk,
                    use_wilson=cfg.use_wilson_curvature,
                    use_feedback=cfg.use_state_feedback,
                    window_size=None if cfg.arch == "llama_rope" else cfg.hybrid_window_size,
                )
            )
        self.layers = nn.ModuleList(layers)

        # Optional System-2 Adaptive Equilibrium Thinking Block placed at network midpoint
        self.think_idx = cfg.n_layers // 2 - 1
        if cfg.n_think_steps > 0:
            self.eq_block = EquilibriumGaugeBlock(
                d_model=cfg.d_model,
                d_ff=cfg.d_ff,
                n_prototypes=min(64, max(16, cfg.d_model // 8)),
                n_think_steps=cfg.n_think_steps,
            )
        else:
            self.eq_block = None

        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight tying

        self.apply(self._init_weights)
        res_std = 0.02 / math.sqrt(2.0 * max(cfg.n_layers, 1))
        gauge_std = 0.05 / math.sqrt(max(cfg.d_model, 1))
        for lyr in self.layers:
            if lyr.layer_type == "attn":
                nn.init.normal_(lyr.mixer.o_proj.weight, mean=0.0, std=res_std)
            else:
                nn.init.normal_(lyr.mixer.out_proj.weight, mean=0.0, std=res_std)
                # Re-apply physics-grounded near-identity gauge init AFTER self.apply(_init_weights)
                if lyr.mixer.gauge_proj is not None:
                    nn.init.normal_(lyr.mixer.gauge_proj.weight, mean=0.0, std=gauge_std)
                    nn.init.zeros_(lyr.mixer.gauge_proj.bias)
                if lyr.mixer.macro_gauge_proj is not None:
                    nn.init.normal_(lyr.mixer.macro_gauge_proj.weight, mean=0.0, std=gauge_std)
                    nn.init.zeros_(lyr.mixer.macro_gauge_proj.bias)
                if lyr.mixer.fb_proj is not None:
                    nn.init.zeros_(lyr.mixer.fb_proj.weight)
            nn.init.normal_(lyr.ffn.w3.weight, mean=0.0, std=res_std)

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
        wilson_weight: float = 0.03,
        caches: list | None = None,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor | list | int]:
        x = self.tok_emb(input_ids)
        new_caches = []
        wilson_losses = []
        kappa_maps = []
        think_steps_used = 0

        for idx, lyr in enumerate(self.layers):
            layer_cache = caches[idx] if caches is not None else None
            if self.cfg.use_checkpoint and self.training and layer_cache is None and not return_aux:
                def _run_lyr(inp, _l=lyr):
                    out, _, aux_d = _l(inp, cache=None, return_aux=False)
                    return out, aux_d["wilson_loss"]
                x, w_l = checkpoint(_run_lyr, x, use_reentrant=False)
                new_caches.append(None)
                if lyr.layer_type == "gauge" and self.cfg.use_wilson_curvature:
                    wilson_losses.append(w_l)
            else:
                x, nc, aux = lyr(x, cache=layer_cache, return_aux=return_aux)
                new_caches.append(nc)
                if lyr.layer_type == "gauge" and self.cfg.use_wilson_curvature:
                    wilson_losses.append(aux["wilson_loss"])
                    if return_aux and "kappa_map" in aux:
                        kappa_maps.append(aux["kappa_map"])

            if self.eq_block is not None and idx == self.think_idx:
                x, think_steps_used = self.eq_block(x, adaptive_halt=(not self.training))

        logits = self.lm_head(self.norm_f(x))
        wilson_mean = (
            torch.stack(wilson_losses).mean()
            if wilson_losses
            else logits.new_tensor(0.0, dtype=torch.float32)
        )

        out: dict = {
            "logits": logits,
            "wilson_loss": wilson_mean,
            "think_steps": think_steps_used,
        }
        if caches is not None or return_aux:
            out["caches"] = new_caches
        if return_aux and kappa_maps:
            out["kappa_map"] = torch.stack(kappa_maps, dim=0).mean(dim=0)  # (B, N_chunks)

        if labels is not None:
            # Standard causal LM shift: logits[:, :-1] predicts labels[:, 1:]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ce_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            total_loss = ce_loss + (wilson_weight * wilson_mean if self.cfg.use_wilson_curvature else 0.0)
            out["ce_loss"] = ce_loss
            out["loss"] = total_loss

        return out

    @torch.no_grad()
    def diagnose_curvature(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor | float]:
        """Real-time Hallucination / Logical Anomaly Radar via Cross-Scale Wilson Curvature."""
        self.eval()
        out = self.forward(input_ids, return_aux=True)
        kmap = out.get("kappa_map", input_ids.new_zeros(input_ids.shape[0], 0, dtype=torch.float32))
        return {
            "chunk_curvature": kmap,
            "mean_curvature": float(kmap.mean().item()) if kmap.numel() > 0 else 0.0,
            "max_curvature": float(kmap.max().item()) if kmap.numel() > 0 else 0.0,
        }

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Fast autoregressive generation using O(1) Gauge State Cache (and KV cache on attn layers)."""
        self.eval()
        out = self.forward(prompt_ids, return_aux=True)
        caches = out["caches"]
        next_logits = out["logits"][:, -1, :]
        generated = [prompt_ids]

        for _ in range(max_new_tokens):
            if temperature <= 1e-5:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                mask = cum_p - sorted_p > top_p
                sorted_p[mask] = 0.0
                sorted_p.div_(sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8))
                sampled = torch.multinomial(sorted_p, num_samples=1)
                next_tok = sorted_idx.gather(-1, sampled)

            generated.append(next_tok)
            if eos_token_id is not None and (next_tok == eos_token_id).all():
                break

            step_out = self.forward(next_tok, caches=caches)
            caches = step_out["caches"]
            next_logits = step_out["logits"][:, -1, :]

        return torch.cat(generated, dim=1)


def build_model(
    arch: str,
    preset: str = "small",
    vocab_size: int = 50304,
    use_checkpoint: bool = False,
    n_think_steps: int | None = None,
) -> HolonomyLM:
    cfg = get_preset_config(
        arch=arch,
        preset=preset,
        vocab_size=vocab_size,
        use_checkpoint=use_checkpoint,
        n_think_steps=n_think_steps,
    )
    return HolonomyLM(cfg)

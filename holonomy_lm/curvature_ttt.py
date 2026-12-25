"""Holonomy-LM V4-Phase 1: Strictly Causal Curvature-Driven Online Test-Time Gauge Training (Curvature-TTT).

First-Principles Physics & Mathematical Guarantees:
  1. STRICT ZERO-LEAKAGE CAUSALITY:
     For every streaming window (chunk c = x[t0:t1]):
       - Step 1 (EVALUATE FIRST): Compute exact next-token NLL on chunk c under current fast weights theta_c
         (including cross-boundary token t0 predicted from carry_logit of chunk c-1 -> exact L-1 token coverage!).
       - Step 2 (ADAPT ONLY ON PAST): Update fast weights theta_c -> theta_{c+1} using ONLY already-observed
         chunk c (tokens t0..t1-1), conditioned on detached incoming recurrent/KV caches from chunks 0..c-1.
       - Step 3 (GAUGE-FRAME REFRESH): Optionally re-encode chunk c under theta_{c+1} (no_grad) so the
         streaming memory state H_{t1} handed to chunk c+1 lives in the exact newly adapted gauge frame.
     Mutating ANY future token in chunk c+1 changes chunk c's evaluated NLL by exactly 0.00e+00!

  2. FOUR CONTROLLED SCIENTIFIC MODES:
     - "frozen"         : Exact streaming baseline (0 updates; bit-identical to full-sequence inference).
     - "curvature_only" : Pure ZERO-LABEL geometric self-alignment (Holonomy exclusive!).
                          Freezes pretrained macro prior (macro_down, macro_up) as renormalization oracle
                          and aligns micro gauge transport to minimize Cross-Scale Wilson Curvature
                          + Anti-Collapse Lie-Algebra Generator Norm Preservation + Elastic Anchor.
     - "causal_lm"      : Architecture-agnostic self-supervised streaming next-token TTT baseline
                          (Dynamic Eval / TTT-LM style; runs fairly on holonomy_full, deltanet_hybrid, llama_rope).
     - "holonomy_joint" : V4 Flagship Curvature-Gated Active-Inference Gauge-TTT (Holonomy exclusive!).
                          Modulates fast-weight learning rate dynamically via each chunk's causal
                          Wilson Curvature Z-score relative to the checkpoint's pretrained curvature prior:
                            g_kappa(c) = clamp(exp(gamma_z * z_kappa(c)), g_min, g_max)
                            eta_eff(c) = eta_0 * g_kappa(c)
                          and optimizes joint causal next-token CE + micro Wilson gauge consistency
                          + anti-collapse generator norm conservation + harmonic elastic anchor pull-back!

  3. ZERO CONTAMINATION / HYGIENIC WEIGHT SNAPSHOTS:
     Pretrained base weights theta_0 are snapshotted before every sequence and restored bit-identically
     in a `finally:` block, guaranteeing zero cross-document drift and leaving `model.eval()` buffers
     (`kappa_ema_mean`, `kappa_ema_std`, `train_call_cnt`) 100% untouched.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gauge_layers import NonAbelianGaugeMixer
from .models import HolonomyLM

TTTMode = Literal["frozen", "curvature_only", "causal_lm", "holonomy_joint"]
FastParamScope = Literal["all_mixers", "gauge_only", "gauge_and_proj", "connection_only"]


@dataclass
class TTTConfig:
    mode: TTTMode = "holonomy_joint"
    window_size: int = 256
    inner_steps: int = 1
    lr: float = 2e-4
    param_scope: FastParamScope = "all_mixers"
    wilson_weight: float = 0.05          # Weight on micro-scaled Wilson curvature (10 * wilson_loss) in joint mode
    norm_preserve_weight: float = 0.5    # Anti-collapse conservation on Lie-algebra generator RMS & rot_gate density
    anchor_weight: float = 1e-2          # Harmonic elastic anchor lambda * ||theta - theta_0||^2 (normalized per param)
    anchor_decay: float = 0.02           # Post-chunk exponential relaxation toward theta_0 (Dynamic-Eval stability)
    curv_lr_gain: float = 0.55           # Sensitivity of 2-sided geometric-shift gain tanh(gain * |z_up|)
    curv_lr_min: float = 0.25            # Conservative LR multiplier on familiar in-distribution chunks (|z_up| ~ 0)
    curv_lr_max: float = 1.60            # Bounded maximum LR multiplier on structured OOD shifts
    corruption_entropy_frac: float = 0.60  # Information-theoretic corruption ceiling: 0.60 * log(vocab_size)
    corruption_shield_cutoff: float = 0.05 # Skip Adam step completely when precision shield drops below cutoff
    grad_clip: float = 1.0
    adam_betas: tuple[float, float] = (0.8, 0.95)
    adam_eps: float = 1e-8
    refresh_cache_after_adapt: bool = True
    think_steps_override: int | None = None
    bf16: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def _detach_tree(obj):
    if obj is None:
        return None
    if torch.is_tensor(obj):
        return obj.detach()
    if isinstance(obj, tuple):
        return tuple(_detach_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_detach_tree(x) for x in obj]
    return obj


def _detach_caches(caches: list | None) -> list | None:
    if caches is None:
        return None
    return [_detach_tree(item) for item in caches]


# Parameter name suffixes inside NonAbelianGaugeMixer / CausalAttentionMixer / eq_block
_CONNECTION_ONLY_KEYS = (
    ".mixer.gauge_proj.",
    ".mixer.gauge_down.",
    ".mixer.rot_gate_proj.",
)

_GAUGE_ONLY_KEYS = (
    ".mixer.gauge_proj.",
    ".mixer.gauge_down.",
    ".mixer.rot_gate_proj.",
    ".mixer.alpha_proj.",
    ".mixer.beta_proj.",
    ".mixer.gamma_proj.",
    ".mixer.macro_gate_proj.",
    ".mixer.fiber_router.",
    ".mixer.fb_weight",
    ".mixer.fb_norm.",
    ".mixer.short_conv.",
    "eq_block.",
)

_GAUGE_AND_PROJ_KEYS = _GAUGE_ONLY_KEYS + (
    ".mixer.q_proj.",
    ".mixer.k_proj.",
    ".mixer.v_proj.",
    ".mixer.out_proj.",
    ".mixer.qkv.",
    ".mixer.o_proj.",
)

_MACRO_ORACLE_KEYS = (
    ".mixer.macro_down.",
    ".mixer.macro_up.",
)


def select_fast_params(
    model: HolonomyLM,
    scope: FastParamScope = "all_mixers",
    freeze_macro_oracle: bool = True,
) -> list[tuple[str, nn.Parameter]]:
    """Select adaptable fast-weight subset while freezing embeddings, LM head, FFNs, and macro oracle."""
    selected: list[tuple[str, nn.Parameter]] = []
    for name, p in model.named_parameters():
        if freeze_macro_oracle and any(k in name for k in _MACRO_ORACLE_KEYS):
            continue
        if scope == "all_mixers":
            is_fast = (".mixer." in name) or name.startswith("eq_block.")
        elif scope == "gauge_and_proj":
            is_fast = any(k in name for k in _GAUGE_AND_PROJ_KEYS)
        elif scope == "gauge_only":
            is_fast = any(k in name for k in _GAUGE_ONLY_KEYS)
        elif scope == "connection_only":
            is_fast = any(k in name for k in _CONNECTION_ONLY_KEYS)
        else:
            raise ValueError(f"Unknown param_scope: {scope}")
        if is_fast:
            selected.append((name, p))
    return selected


class _GaugeActivityMonitor:
    """Lightweight differentiable hook capturing Lie-algebra generator RMS and sparse rotation gate density.

    Used to mathematically block trivial flat-gauge collapse (Omega -> 0 or eta -> 0) during Curvature-TTT
    without modifying NonAbelianGaugeMixer's forward return API!
    """

    def __init__(self, model: HolonomyLM) -> None:
        self._handles: list = []
        self.gen_rms: list[torch.Tensor] = []
        self.eta_mean: list[torch.Tensor] = []
        self.active: bool = False

        for lyr in model.layers:
            if isinstance(lyr.mixer, NonAbelianGaugeMixer):
                if lyr.mixer.gauge_proj is not None:
                    self._handles.append(lyr.mixer.gauge_proj.register_forward_hook(self._on_gauge_proj))
                if lyr.mixer.rot_gate_proj is not None:
                    self._handles.append(lyr.mixer.rot_gate_proj.register_forward_hook(self._on_rot_gate))

    def _on_gauge_proj(self, _mod, _inp, output: torch.Tensor) -> None:
        if self.active:
            self.gen_rms.append(output.float().pow(2).mean().add(1e-8).sqrt())

    def _on_rot_gate(self, _mod, _inp, output: torch.Tensor) -> None:
        if self.active:
            self.eta_mean.append(torch.sigmoid(output.float()).mean())

    def reset(self) -> None:
        self.gen_rms.clear()
        self.eta_mean.clear()

    def mean_gen_rms_float(self) -> float:
        if not self.gen_rms:
            return 0.0
        return float(torch.stack([t.detach() for t in self.gen_rms]).mean().item())

    def mean_eta_float(self) -> float:
        if not self.eta_mean:
            return 0.0
        return float(torch.stack([t.detach() for t in self.eta_mean]).mean().item())

    def snapshot_refs(self) -> tuple[list[float], list[float]]:
        return (
            [float(t.detach().item()) for t in self.gen_rms],
            [float(t.detach().item()) for t in self.eta_mean],
        )

    def conservation_loss(
        self,
        ref_gen_rms: list[float],
        ref_eta_mean: list[float],
        device: torch.device,
    ) -> torch.Tensor:
        terms = []
        for cur, ref in zip(self.gen_rms, ref_gen_rms):
            terms.append(((cur / (ref + 1e-4)) - 1.0).pow(2))
        for cur, ref in zip(self.eta_mean, ref_eta_mean):
            terms.append((cur - ref).pow(2))
        if not terms:
            return torch.tensor(0.0, device=device, dtype=torch.float32)
        return torch.stack(terms).mean()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class CurvatureTTTEngine:
    """Strictly causal streaming online Test-Time Gauge Training engine for Holonomy-LM."""

    def __init__(self, model: HolonomyLM, cfg: TTTConfig) -> None:
        self.model = model
        self.cfg = cfg
        self.device = next(model.parameters()).device
        self.amp_enabled = bool(cfg.bf16 and self.device.type == "cuda")
        self.amp_dtype = torch.bfloat16 if self.amp_enabled else torch.float32

        if cfg.mode in ("curvature_only", "holonomy_joint") and not model.cfg.use_wilson_curvature:
            raise ValueError(
                f"TTT mode='{cfg.mode}' requires a Holonomy model with use_wilson_curvature=True "
                f"(got arch='{model.cfg.arch}'). Use mode='frozen' or 'causal_lm' for non-Holonomy baselines."
            )

        freeze_macro = cfg.mode in ("curvature_only", "holonomy_joint")
        self.fast_params = select_fast_params(model, scope=cfg.param_scope, freeze_macro_oracle=freeze_macro)
        if cfg.mode != "frozen" and not self.fast_params:
            raise ValueError(
                f"No fast parameters selected for arch='{model.cfg.arch}' with param_scope='{cfg.param_scope}'."
            )

        self.total_params = sum(p.numel() for p in model.parameters())
        self.n_fast_params = sum(p.numel() for _, p in self.fast_params)
        self.pct_fast_params = 100.0 * self.n_fast_params / max(self.total_params, 1)

        # Capture pretrained curvature priors:
        #   - V4 Multi-Scale MERA Pyramid priors (shallow/mid/deep strata -> senses BOTH syntax & semantic OOD!)
        #   - V3/V3.5 fallback upstream eq_block prior
        self.prior_mu_log_k: float | None = None
        self.prior_std_log_k: float = 0.5
        if (
            model.eq_block is not None
            and hasattr(model.eq_block, "kappa_ema_steps")
            and int(model.eq_block.kappa_ema_steps.item()) > 0
        ):
            self.prior_mu_log_k = float(model.eq_block.kappa_ema_mean.item())
            self.prior_std_log_k = max(float(model.eq_block.kappa_ema_std.item()), 0.05)

        self.mera_prior_mu: list[float] | None = None
        self.mera_prior_std: list[float] | None = None
        if hasattr(model, "mera_ema_steps") and (model.mera_ema_steps > 0).any():
            self.mera_prior_mu = [float(v) for v in model.mera_ema_mean.tolist()]
            self.mera_prior_std = [max(float(v), 0.05) for v in model.mera_ema_std.tolist()]
            self.mera_prior_valid = [int(v) > 0 for v in model.mera_ema_steps.tolist()]
        else:
            self.mera_prior_valid = []

    def _snapshot_fast_weights(self) -> tuple[dict[str, torch.Tensor], dict[str, bool], dict[str, float]]:
        orig_req = {n: p.requires_grad for n, p in self.model.named_parameters()}
        snapshot = {n: p.detach().clone() for n, p in self.fast_params}
        gauge_w0_norms = {
            n: float(p.detach().float().norm().item())
            for n, p in self.fast_params
            if n.endswith(".mixer.gauge_proj.weight")
        }
        return snapshot, orig_req, gauge_w0_norms

    def _restore_fast_weights(
        self,
        snapshot: dict[str, torch.Tensor],
        orig_req: dict[str, bool],
    ) -> None:
        with torch.no_grad():
            for n, p in self.fast_params:
                p.copy_(snapshot[n])
                p.grad = None
            for n, p in self.model.named_parameters():
                p.requires_grad_(orig_req[n])

    def _configure_grad_flags(self) -> None:
        fast_set = {n for n, _ in self.fast_params}
        for n, p in self.model.named_parameters():
            p.requires_grad_(n in fast_set)

    def _anchor_loss(self, snapshot: dict[str, torch.Tensor], gauge_w0_norms: dict[str, float]) -> torch.Tensor:
        """Mean-squared elastic anchor penalty ||theta - theta_0||^2 + global gauge weight-norm conservation."""
        acc = torch.tensor(0.0, device=self.device, dtype=torch.float32)
        for n, p in self.fast_params:
            diff = p.float() - snapshot[n].float()
            acc = acc + diff.pow(2).mean()
        acc = acc / max(len(self.fast_params), 1)

        if gauge_w0_norms and self.cfg.mode in ("curvature_only", "holonomy_joint"):
            w_terms = []
            for n, p in self.fast_params:
                if n in gauge_w0_norms:
                    w0 = gauge_w0_norms[n]
                    wn = p.float().pow(2).sum().add(1e-8).sqrt()
                    w_terms.append(((wn / (w0 + 1e-4)) - 1.0).pow(2))
            if w_terms:
                acc = acc + 5.0 * torch.stack(w_terms).mean()
        return acc

    def _compute_curv_lr_mult(
        self,
        log_k_up: float | None,
        chunk_nll: float | None,
        online_log_ks: list[float],
        mera_log_vec: list[float | None] | None = None,
    ) -> tuple[float, float, float]:
        """Friston Precision-Weighted Band-Pass Active-Inference Curvature Gate (V4 Multi-Scale!).

        Uses V4 Multi-Scale MERA Pyramid priors (shallow/mid/deep) when calibrated (catching BOTH shallow
        syntactic shifts AND deep semantic domain shifts!), or layer-matched upstream prior for V3/V3.5:
          1. Two-sided geometric shift distance `d = max_scale(|z_s|)`:
               - Familiar in-distribution (`d ~ 0`): conservative step `curv_lr_min` (0.25x -> zero ID drift!)
               - Structured OOD OR Deep Semantic OOD (`d >> 0`): boosts plasticity `curv_lr_min -> curv_lr_max`!
          2. Information-theoretic Friston Precision Shield against corrupt/noisy bursts:
               - When chunk surprise exceeds `0.60 * log(vocab_size)` (amplified by sudden curvature jumps),
                 sensory precision `Pi -> 0` gates OFF weight updates to prevent memory poisoning!

        Returns:
            (curv_z, lr_mult, precision_shield)
        """
        if self.cfg.mode != "holonomy_joint" or (log_k_up is None and not mera_log_vec):
            return 0.0, 1.0, 1.0

        # V4 Multi-Scale MERA Spectrum Z-Score (captures shallow syntax + mid structure + deep domain!)
        z: float | None = None
        if self.mera_prior_mu is not None and mera_log_vec:
            scale_zs = []
            for s_idx, lk in enumerate(mera_log_vec):
                if lk is not None and s_idx < len(self.mera_prior_valid) and self.mera_prior_valid[s_idx]:
                    zs = max(-4.0, min(4.0, (lk - self.mera_prior_mu[s_idx]) / self.mera_prior_std[s_idx]))
                    scale_zs.append(zs)
            if scale_zs:
                z = max(scale_zs, key=abs)

        if z is None:
            if log_k_up is None:
                return 0.0, 1.0, 1.0
            if self.prior_mu_log_k is not None:
                mu = self.prior_mu_log_k
                sd = self.prior_std_log_k
            elif len(online_log_ks) >= 1:
                mu = sum(online_log_ks) / len(online_log_ks)
                if len(online_log_ks) >= 2:
                    var = sum((v - mu) ** 2 for v in online_log_ks) / len(online_log_ks)
                    sd = max(math.sqrt(var), 0.05)
                else:
                    sd = 0.35
            else:
                return 0.0, 1.0, 1.0
            z = max(-4.0, min(4.0, (log_k_up - mu) / max(sd, 0.05)))

        d_shift = abs(z)
        shift_gain = self.cfg.curv_lr_min + (self.cfg.curv_lr_max - self.cfg.curv_lr_min) * math.tanh(
            self.cfg.curv_lr_gain * d_shift
        )

        # Friston sensory-precision shield against corrupted / random noise bursts
        precision = 1.0
        if chunk_nll is not None and self.cfg.corruption_entropy_frac > 0.0:
            log_v = math.log(max(self.model.cfg.vocab_size, 2))
            s_thresh = self.cfg.corruption_entropy_frac * log_v
            local_jump = 0.0
            if online_log_ks and log_k_up is not None:
                local_mu = sum(online_log_ks) / len(online_log_ks)
                local_jump = max(0.0, log_k_up - local_mu)
            # Only let curvature jump accelerate the shield when surprise is already elevated (> 0.48 * log(V))
            jump_boost = 1.5 * max(0.0, local_jump - 0.15) if (chunk_nll > 0.48 * log_v) else 0.0
            logit_corrupt = 2.5 * (chunk_nll - s_thresh + jump_boost)
            logit_corrupt = max(-30.0, min(30.0, logit_corrupt))
            precision = 1.0 / (1.0 + math.exp(logit_corrupt))

        return z, shift_gain * precision, precision

    def _sync_if_cuda(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _adapt_on_chunk(
        self,
        chunk_ids: torch.Tensor,
        caches_before: list | None,
        opt: torch.optim.Optimizer,
        snapshot: dict[str, torch.Tensor],
        gauge_w0_norms: dict[str, float],
        monitor: _GaugeActivityMonitor,
        ref_gen_rms: list[float],
        ref_eta_mean: list[float],
        lr_mult: float,
    ) -> dict:
        """Perform K_ttt strictly causal inner gradient steps on ALREADY-OBSERVED chunk_ids."""
        cfg = self.cfg
        if chunk_ids.shape[1] < 2 or cfg.inner_steps <= 0:
            return {"did_step": False, "last_loss": 0.0}

        eff_lr = cfg.lr * lr_mult
        for pg in opt.param_groups:
            pg["lr"] = eff_lr

        last_loss = 0.0
        did_step = False
        # Keep model in eval() so kappa_ema buffers and train_call_cnt stay 100% untouched!
        self.model.eval()

        with torch.enable_grad():
            for _ in range(cfg.inner_steps):
                opt.zero_grad(set_to_none=True)
                monitor.reset()
                monitor.active = cfg.mode in ("curvature_only", "holonomy_joint")
                try:
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=self.amp_dtype,
                        enabled=self.amp_enabled,
                    ):
                        out = self.model(
                            chunk_ids,
                            caches=caches_before,
                            return_aux=False,
                            think_steps_override=cfg.think_steps_override,
                        )
                finally:
                    monitor.active = False

                if cfg.mode == "curvature_only":
                    w_loss = out["wilson_loss"].float()
                    if not w_loss.requires_grad:
                        continue
                    norm_loss = monitor.conservation_loss(ref_gen_rms, ref_eta_mean, self.device)
                    anc_loss = self._anchor_loss(snapshot, gauge_w0_norms)
                    loss = 10.0 * w_loss + cfg.norm_preserve_weight * norm_loss + cfg.anchor_weight * anc_loss
                elif cfg.mode == "causal_lm":
                    logits = out["logits"][:, :-1, :].float()
                    targets = chunk_ids[:, 1:]
                    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
                    anc_loss = self._anchor_loss(snapshot, gauge_w0_norms)
                    loss = ce + cfg.anchor_weight * anc_loss
                else:  # holonomy_joint
                    logits = out["logits"][:, :-1, :].float()
                    targets = chunk_ids[:, 1:]
                    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
                    w_loss = out["wilson_loss"].float()
                    norm_loss = monitor.conservation_loss(ref_gen_rms, ref_eta_mean, self.device)
                    anc_loss = self._anchor_loss(snapshot, gauge_w0_norms)
                    loss = (
                        ce
                        + cfg.wilson_weight * (10.0 * w_loss)
                        + cfg.norm_preserve_weight * norm_loss
                        + cfg.anchor_weight * anc_loss
                    )

                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True)
                    break

                loss.backward()
                grad_params = [p for _, p in self.fast_params if p.grad is not None]
                if not grad_params:
                    continue
                if cfg.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(grad_params, cfg.grad_clip)
                opt.step()
                last_loss = float(loss.item())
                did_step = True

        # Harmonic exponential pull-back toward pretrained base weights (prevents long-stream drift)
        if did_step and cfg.anchor_decay > 0.0:
            d = cfg.anchor_decay
            with torch.no_grad():
                for n, p in self.fast_params:
                    p.mul_(1.0 - d).add_(snapshot[n], alpha=d)

        return {"did_step": did_step, "last_loss": last_loss}

    def evaluate_sequence(
        self,
        token_ids: torch.Tensor,
        adapt_last_chunk: bool = False,
    ) -> dict:
        """Strictly causal streaming evaluation + online TTT on a single sequence `(L,)` or `(1, L)`.

        Always restores model weights bit-identically before returning!
        """
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)
        assert token_ids.dim() == 2 and token_ids.shape[0] == 1, f"Expected (1, L), got {tuple(token_ids.shape)}"
        token_ids = token_ids.to(self.device)
        L = int(token_ids.shape[1])
        assert L >= 2, f"Need at least 2 tokens, got L={L}"

        cfg = self.cfg
        W = max(2, int(cfg.window_size))
        chunk_bounds = [(t0, min(t0 + W, L)) for t0 in range(0, L, W)]
        n_chunks = len(chunk_bounds)

        snapshot, orig_req, gauge_w0_norms = self._snapshot_fast_weights()
        monitor = _GaugeActivityMonitor(self.model)
        self.model.eval()

        try:
            opt = None
            if cfg.mode != "frozen":
                self._configure_grad_flags()
                opt = torch.optim.Adam(
                    [p for _, p in self.fast_params],
                    lr=cfg.lr,
                    betas=cfg.adam_betas,
                    eps=cfg.adam_eps,
                )

            caches = None
            carry_logit = None
            online_log_ks: list[float] = []
            per_chunk: list[dict] = []

            total_nll_sum = 0.0
            total_tok_cnt = 0
            later_nll_sum = 0.0
            later_tok_cnt = 0
            half_nll_sum = 0.0
            half_tok_cnt = 0
            total_eval_ms = 0.0
            total_adapt_ms = 0.0

            half_start = max(1, n_chunks // 2)

            for c_idx, (t0, t1) in enumerate(chunk_bounds):
                chunk = token_ids[:, t0:t1]
                w_c = t1 - t0
                caches_before = _detach_caches(caches)

                # --- STEP 1: STRICTLY CAUSAL EVALUATION UNDER CURRENT WEIGHTS theta_c ---
                self._sync_if_cuda()
                t_ev0 = time.perf_counter()
                monitor.reset()
                monitor.active = True
                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=self.amp_dtype,
                        enabled=self.amp_enabled,
                    ):
                        out_ev = self.model(
                            chunk,
                            caches=caches_before,
                            return_aux=True,
                            think_steps_override=cfg.think_steps_override,
                        )
                monitor.active = False
                self._sync_if_cuda()
                eval_ms = (time.perf_counter() - t_ev0) * 1000.0
                total_eval_ms += eval_ms

                logits_ev = out_ev["logits"].float()
                if c_idx > 0 and carry_logit is not None:
                    if w_c > 1:
                        pred_logits = torch.cat([carry_logit.float(), logits_ev[:, :-1, :]], dim=1)
                    else:
                        pred_logits = carry_logit.float()
                    targets = chunk
                else:
                    pred_logits = logits_ev[:, :-1, :]
                    targets = chunk[:, 1:]

                n_eval_toks = int(targets.numel())
                chunk_nll_sum = float(
                    F.cross_entropy(
                        pred_logits.reshape(-1, pred_logits.size(-1)),
                        targets.reshape(-1),
                        reduction="sum",
                    ).item()
                )
                chunk_nll = chunk_nll_sum / max(n_eval_toks, 1)
                chunk_ppl = math.exp(min(chunk_nll, 20.0))

                total_nll_sum += chunk_nll_sum
                total_tok_cnt += n_eval_toks
                if c_idx >= 1:
                    later_nll_sum += chunk_nll_sum
                    later_tok_cnt += n_eval_toks
                if c_idx >= half_start:
                    half_nll_sum += chunk_nll_sum
                    half_tok_cnt += n_eval_toks

                kmap = out_ev.get("kappa_map", None)
                kappa_before = float(kmap.mean().item()) if (kmap is not None and kmap.numel() > 0) else 0.0
                up_kmap = out_ev.get("upstream_kappa_map", kmap)
                log_k_up = (
                    float(torch.log(up_kmap.float().clamp_min(1e-4)).mean().item())
                    if (up_kmap is not None and up_kmap.numel() > 0)
                    else None
                )
                rot_gate_before = float(out_ev.get("mean_rot_gate", 0.0))
                think_depth = float(out_ev.get("think_steps", 0.0))
                gen_rms_before = monitor.mean_gen_rms_float()
                ref_gen_rms, ref_eta_mean = monitor.snapshot_refs()

                curv_z, lr_mult, precision_shield = self._compute_curv_lr_mult(
                    log_k_up=log_k_up,
                    chunk_nll=chunk_nll,
                    online_log_ks=online_log_ks,
                    mera_log_vec=out_ev.get("mera_log_kappa_vec", None),
                )
                # Only update clean local baseline when sensory precision is intact (don't pollute baseline with noise!)
                if log_k_up is not None and precision_shield >= 0.5:
                    online_log_ks.append(log_k_up)

                # --- STEP 2: STRICTLY CAUSAL ONLINE ADAPTATION ON ALREADY-SEEN CHUNK c ---
                shielded = (cfg.mode == "holonomy_joint") and (precision_shield < cfg.corruption_shield_cutoff)
                should_adapt = (
                    cfg.mode != "frozen"
                    and opt is not None
                    and (not shielded)
                    and (c_idx < n_chunks - 1 or adapt_last_chunk)
                    and w_c >= 2
                )
                adapt_ms = 0.0
                kappa_after = kappa_before
                rot_gate_after = rot_gate_before
                gen_rms_after = gen_rms_before
                did_step = False

                if should_adapt:
                    self._sync_if_cuda()
                    t_ad0 = time.perf_counter()
                    ad_info = self._adapt_on_chunk(
                        chunk_ids=chunk,
                        caches_before=caches_before,
                        opt=opt,
                        snapshot=snapshot,
                        gauge_w0_norms=gauge_w0_norms,
                        monitor=monitor,
                        ref_gen_rms=ref_gen_rms,
                        ref_eta_mean=ref_eta_mean,
                        lr_mult=lr_mult,
                    )
                    did_step = bool(ad_info["did_step"])

                    # --- STEP 3: GAUGE-FRAME CACHE REFRESH (still strictly using ONLY chunk c!) ---
                    if did_step and cfg.refresh_cache_after_adapt:
                        monitor.reset()
                        monitor.active = True
                        with torch.no_grad():
                            with torch.amp.autocast(
                                device_type=self.device.type,
                                dtype=self.amp_dtype,
                                enabled=self.amp_enabled,
                            ):
                                out_ref = self.model(
                                    chunk,
                                    caches=caches_before,
                                    return_aux=True,
                                    think_steps_override=cfg.think_steps_override,
                                )
                        monitor.active = False
                        caches = _detach_caches(out_ref["caches"])
                        carry_logit = out_ref["logits"][:, -1:, :].detach()
                        kmap_a = out_ref.get("kappa_map", None)
                        if kmap_a is not None and kmap_a.numel() > 0:
                            kappa_after = float(kmap_a.mean().item())
                        rot_gate_after = float(out_ref.get("mean_rot_gate", rot_gate_before))
                        gen_rms_after = monitor.mean_gen_rms_float()
                    else:
                        caches = _detach_caches(out_ev["caches"])
                        carry_logit = out_ev["logits"][:, -1:, :].detach()

                    self._sync_if_cuda()
                    adapt_ms = (time.perf_counter() - t_ad0) * 1000.0
                    total_adapt_ms += adapt_ms
                else:
                    caches = _detach_caches(out_ev["caches"])
                    carry_logit = out_ev["logits"][:, -1:, :].detach()

                per_chunk.append(
                    {
                        "chunk_idx": c_idx,
                        "start_tok": t0,
                        "end_tok": t1,
                        "n_tokens": n_eval_toks,
                        "nll": round(chunk_nll, 5),
                        "ppl": round(chunk_ppl, 3),
                        "kappa_before": round(kappa_before, 6),
                        "kappa_after": round(kappa_after, 6),
                        "curv_z": round(curv_z, 3),
                        "lr_mult": round(lr_mult, 3),
                        "precision_shield": round(precision_shield, 4),
                        "shielded": shielded,
                        "gen_rms_before": round(gen_rms_before, 5),
                        "gen_rms_after": round(gen_rms_after, 5),
                        "rot_gate_before": round(rot_gate_before, 5),
                        "rot_gate_after": round(rot_gate_after, 5),
                        "think_depth": round(think_depth, 3),
                        "adapted": did_step,
                        "eval_ms": round(eval_ms, 2),
                        "adapt_ms": round(adapt_ms, 2),
                    }
                )

            overall_nll = total_nll_sum / max(total_tok_cnt, 1)
            later_nll = later_nll_sum / max(later_tok_cnt, 1) if later_tok_cnt > 0 else overall_nll
            half_nll = half_nll_sum / max(half_tok_cnt, 1) if half_tok_cnt > 0 else overall_nll

            adapted_chunks = [c for c in per_chunk if c["adapted"]]
            if adapted_chunks:
                mean_kb = sum(c["kappa_before"] for c in adapted_chunks) / len(adapted_chunks)
                mean_ka = sum(c["kappa_after"] for c in adapted_chunks) / len(adapted_chunks)
                gb = sum(c["gen_rms_before"] for c in adapted_chunks) / len(adapted_chunks)
                ga = sum(c["gen_rms_after"] for c in adapted_chunks) / len(adapted_chunks)
                rb = sum(c["rot_gate_before"] for c in adapted_chunks) / len(adapted_chunks)
                ra = sum(c["rot_gate_after"] for c in adapted_chunks) / len(adapted_chunks)
                mean_lrm = sum(c["lr_mult"] for c in adapted_chunks) / len(adapted_chunks)
                gen_ret = ga / max(gb, 1e-6) if gb > 1e-6 else 1.0
                rot_ret = ra / max(rb, 1e-6) if rb > 1e-6 else 1.0
            else:
                mean_kb = sum(c["kappa_before"] for c in per_chunk) / max(len(per_chunk), 1)
                mean_ka = mean_kb
                mean_lrm = 1.0
                gen_ret = 1.0
                rot_ret = 1.0

            return {
                "arch": self.model.cfg.arch,
                "mode": cfg.mode,
                "param_scope": cfg.param_scope,
                "n_fast_params": self.n_fast_params,
                "pct_fast_params": round(self.pct_fast_params, 2),
                "seq_len": L,
                "window_size": W,
                "n_chunks": n_chunks,
                "total_tokens": total_tok_cnt,
                "overall_nll": round(overall_nll, 5),
                "overall_ppl": round(math.exp(min(overall_nll, 20.0)), 3),
                "first_chunk_ppl": per_chunk[0]["ppl"],
                "later_chunks_ppl": round(math.exp(min(later_nll, 20.0)), 3),
                "last_half_ppl": round(math.exp(min(half_nll, 20.0)), 3),
                "mean_kappa_before": round(mean_kb, 6),
                "mean_kappa_after": round(mean_ka, 6),
                "kappa_change_pct": round(100.0 * (mean_ka - mean_kb) / max(mean_kb, 1e-6), 2) if mean_kb > 1e-6 else 0.0,
                "gen_rms_retention": round(gen_ret, 4),
                "rot_gate_retention": round(rot_ret, 4),
                "mean_lr_mult": round(mean_lrm, 3),
                "total_eval_ms": round(total_eval_ms, 2),
                "total_adapt_ms": round(total_adapt_ms, 2),
                "per_chunk": per_chunk,
            }
        finally:
            monitor.close()
            self._restore_fast_weights(snapshot, orig_req)

    def adapt_prefix_and_generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.9,
        eos_token_id: int | None = None,
        repetition_penalty: float = 1.1,
    ) -> tuple[torch.Tensor, dict]:
        """Causally adapt fast weights over prompt chunks, generate continuation, then cleanly restore theta_0!"""
        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        assert prompt_ids.dim() == 2 and prompt_ids.shape[0] == 1
        prompt_ids = prompt_ids.to(self.device)
        L = int(prompt_ids.shape[1])

        cfg = self.cfg
        W = max(2, int(cfg.window_size))
        chunk_bounds = [(t0, min(t0 + W, L)) for t0 in range(0, L, W)]

        snapshot, orig_req, gauge_w0_norms = self._snapshot_fast_weights()
        monitor = _GaugeActivityMonitor(self.model)
        self.model.eval()

        try:
            opt = None
            if cfg.mode != "frozen":
                self._configure_grad_flags()
                opt = torch.optim.Adam(
                    [p for _, p in self.fast_params],
                    lr=cfg.lr,
                    betas=cfg.adam_betas,
                    eps=cfg.adam_eps,
                )

            caches = None
            next_logits = None
            online_log_ks: list[float] = []
            kappas_before, kappas_after = [], []

            for t0, t1 in chunk_bounds:
                chunk = prompt_ids[:, t0:t1]
                caches_before = _detach_caches(caches)

                monitor.reset()
                monitor.active = True
                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=self.amp_dtype,
                        enabled=self.amp_enabled,
                    ):
                        out_ev = self.model(
                            chunk,
                            caches=caches_before,
                            return_aux=True,
                            think_steps_override=cfg.think_steps_override,
                        )
                monitor.active = False
                kmap = out_ev.get("kappa_map", None)
                kb = float(kmap.mean().item()) if (kmap is not None and kmap.numel() > 0) else 0.0
                kappas_before.append(kb)
                up_kmap = out_ev.get("upstream_kappa_map", kmap)
                log_k_up = (
                    float(torch.log(up_kmap.float().clamp_min(1e-4)).mean().item())
                    if (up_kmap is not None and up_kmap.numel() > 0)
                    else None
                )
                chunk_nll_p = None
                if (t1 - t0) >= 2:
                    lg_p = out_ev["logits"][:, :-1, :].float()
                    chunk_nll_p = float(
                        F.cross_entropy(lg_p.reshape(-1, lg_p.size(-1)), chunk[:, 1:].reshape(-1)).item()
                    )
                ref_gen_rms, ref_eta_mean = monitor.snapshot_refs()

                _, lr_mult, precision_shield = self._compute_curv_lr_mult(
                    log_k_up=log_k_up,
                    chunk_nll=chunk_nll_p,
                    online_log_ks=online_log_ks,
                    mera_log_vec=out_ev.get("mera_log_kappa_vec", None),
                )
                if log_k_up is not None and precision_shield >= 0.5:
                    online_log_ks.append(log_k_up)

                shielded = (cfg.mode == "holonomy_joint") and (precision_shield < cfg.corruption_shield_cutoff)
                if cfg.mode != "frozen" and opt is not None and (not shielded) and (t1 - t0) >= 2:
                    ad_info = self._adapt_on_chunk(
                        chunk_ids=chunk,
                        caches_before=caches_before,
                        opt=opt,
                        snapshot=snapshot,
                        gauge_w0_norms=gauge_w0_norms,
                        monitor=monitor,
                        ref_gen_rms=ref_gen_rms,
                        ref_eta_mean=ref_eta_mean,
                        lr_mult=lr_mult,
                    )
                    if ad_info["did_step"] and cfg.refresh_cache_after_adapt:
                        with torch.no_grad():
                            with torch.amp.autocast(
                                device_type=self.device.type,
                                dtype=self.amp_dtype,
                                enabled=self.amp_enabled,
                            ):
                                out_ref = self.model(
                                    chunk,
                                    caches=caches_before,
                                    return_aux=True,
                                    think_steps_override=cfg.think_steps_override,
                                )
                        caches = _detach_caches(out_ref["caches"])
                        next_logits = out_ref["logits"][:, -1, :].detach()
                        km_a = out_ref.get("kappa_map", None)
                        kappas_after.append(float(km_a.mean().item()) if (km_a is not None and km_a.numel() > 0) else kb)
                    else:
                        caches = _detach_caches(out_ev["caches"])
                        next_logits = out_ev["logits"][:, -1, :].detach()
                        kappas_after.append(kb)
                else:
                    caches = _detach_caches(out_ev["caches"])
                    next_logits = out_ev["logits"][:, -1, :].detach()
                    kappas_after.append(kb)

            # Autoregressive O(1) streaming decode under adapted fast weights & exact adapted cache!
            generated = [prompt_ids]
            recent_tokens = prompt_ids.clone()
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    logits_step = next_logits.float().clone()
                    if repetition_penalty > 1.0 + 1e-6:
                        window = recent_tokens[:, -64:]
                        uniq = window[0].unique()
                        vals = logits_step[0, uniq]
                        logits_step[0, uniq] = torch.where(
                            vals > 0, vals / repetition_penalty, vals * repetition_penalty
                        )

                    if temperature <= 1e-5:
                        next_tok = logits_step.argmax(dim=-1, keepdim=True)
                    else:
                        probs = F.softmax(logits_step / temperature, dim=-1)
                        sorted_p, sorted_idx = torch.sort(probs, descending=True)
                        cum_p = torch.cumsum(sorted_p, dim=-1)
                        sorted_p[cum_p - sorted_p > top_p] = 0.0
                        sorted_p.div_(sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8))
                        next_tok = sorted_idx.gather(-1, torch.multinomial(sorted_p, num_samples=1))

                    generated.append(next_tok)
                    recent_tokens = torch.cat([recent_tokens, next_tok], dim=1)
                    if eos_token_id is not None and int(next_tok.item()) == eos_token_id:
                        break

                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=self.amp_dtype,
                        enabled=self.amp_enabled,
                    ):
                        step_out = self.model(
                            next_tok,
                            caches=caches,
                            think_steps_override=cfg.think_steps_override,
                        )
                    caches = _detach_caches(step_out["caches"])
                    next_logits = step_out["logits"][:, -1, :].detach()

            info = {
                "mode": cfg.mode,
                "prompt_len": L,
                "prompt_chunks": len(chunk_bounds),
                "mean_kappa_before": round(sum(kappas_before) / max(len(kappas_before), 1), 6),
                "mean_kappa_after": round(sum(kappas_after) / max(len(kappas_after), 1), 6),
            }
            return torch.cat(generated, dim=1), info
        finally:
            monitor.close()
            self._restore_fast_weights(snapshot, orig_req)

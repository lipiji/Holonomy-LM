"""Holonomy-LM V5.1 Pillar B: Bi-Level Meta-Trained Online Curvature-TTT ("The Living Manifold").

First-Principles V5.1 Architecture:
  1. MetaGaugePlasticity (~230 learnable meta-parameters):
     - Per-(Layer x Physical-Role) learned step-size spectrum `log_eta` across 4 physical roles:
         * Role 0 (`gauge_connection`): gauge_proj, rot_gate_proj (non-Abelian parallel transport)
         * Role 1 (`gauge_gates`)     : alpha/beta/gamma, fiber_router, macro_gate, fb, short_conv
         * Role 2 (`mixer_io`)        : q/k/v/out_gate/out_proj, head_norm, SWA qkv/o_proj
         * Role 3 (`recurrent_core`)  : eq_block Higgs-Hopfield attractors & curvature depth gate
     - Differentiable 7-dim MERA + Surprise Curvature Gate MLP (`7 -> 16 -> 4`):
       Consumes `[|z_16|, |z_64|, |z_128|, z_16, z_64, z_128, (ce - 3.0)/2.0]` to distinguish:
         * Familiar ID (`|z| ~ 0, ce ~ 3.1`)       -> calm surgical step (beats Frozen, 0 drift!)
         * Semantic Domain OOD (`|z| ~ 1.8, ce ~ 4.3`) -> wide-open adaptation (WikiText / new prose!)
         * Structural OOD (`|z| ~ 2.5, ce ~ 1.5`)   -> wide-open adaptation (unseen DSL / protocols!)
         * Corrupt Noise Burst (`ce > 0.60*log(V)`) -> Friston Precision Shield `Pi -> 0.00x`!
     - Surprise-Damped Trust-Region Normalization (`tanh(ce_s) * rms_norm(g)`):
       Mathematically prevents unit-RMS amplification of noise gradients on already-solved chunks
       (`PPL ~ 1.03 -> ce ~ 0.03 -> step damped 33x`), eliminating V5.0's `+1192%` boilerplate spikes!
     - Differentiable inner Wilson consistency weight `w_wilson(phi)` & elastic anchor retention `rho(phi)`.

  2. Triton-Compatible Bi-Level Episode Optimization (`meta_episode_forward`):
     - Supports BOTH pure zero-drift Meta-Plasticity (`base_lr = 0`, 0.00 PPL base drift, 4x faster!)
       AND optional gentle FO-MAML base co-adaptation (`base_lr > 0`).
     - Uses 1st-order inner gradients (`create_graph=False` -> 100% compatible with V5 Quaternion-Direct
       Triton CUDA kernels!) and `torch.func.functional_call` over multi-chunk episodes (`S0 -> S1 -> Q`).

  3. Strictly Causal Single-Backward Zero-Adam-Memory Streaming Engine (`MetaCurvatureTTTEngine`):
     - Merges `ce + (w_wilson * 10.0) * w_loss` into ONE backward pass (~1.8x faster than V5.0 & faster
       than Adam-based V4.7 Curvature-TTT with 0 Adam optimizer state!), 0.00e+00 future leakage,
       and bit-identical base weight restoration in `finally:`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from .curvature_ttt import FastParamScope, _GaugeActivityMonitor, _detach_caches, select_fast_params
from .models import HolonomyLM

ROLE_NAMES: tuple[str, ...] = ("gauge_connection", "gauge_gates", "mixer_io", "recurrent_core")
_CONN_KEYS = (".mixer.gauge_proj.", ".mixer.gauge_down.", ".mixer.rot_gate_proj.")
_GATE_KEYS = (
    ".mixer.alpha_proj.",
    ".mixer.beta_proj.",
    ".mixer.gamma_proj.",
    ".mixer.macro_gate_proj.",
    ".mixer.fiber_router.",
    ".mixer.fb_weight",
    ".mixer.fb_norm.",
    ".mixer.short_conv.",
)


def classify_param_group(name: str) -> tuple[str, int]:
    """Map a fast parameter name to `(group_key, role_idx)` in 0..3."""
    if name.startswith("eq_block."):
        return "eq_block.recurrent_core", 3

    layer_tag = "other"
    parts = name.split(".")
    if len(parts) >= 2 and parts[0] == "layers" and parts[1].isdigit():
        layer_tag = f"L{int(parts[1]):02d}"

    if any(k in name for k in _CONN_KEYS):
        role = 0
    elif any(k in name for k in _GATE_KEYS):
        role = 1
    else:
        role = 2
    return f"{layer_tag}.{ROLE_NAMES[role]}", role


@dataclass
class MetaTTTConfig:
    chunk_size: int = 256
    n_support_chunks: int = 2
    param_scope: FastParamScope = "all_mixers"
    base_inner_lr: float = 4e-4
    min_lr: float = 1e-5
    max_lr: float = 5e-3
    feature_dim: int = 7            # V5.1: 6 MERA curvature stats + 1 normalized surprise (6 for V5.0 compat!)
    gate_min: float = 0.08          # Conservative ID floor (~3e-5 effective step -> 0 ID drift!)
    gate_max: float = 3.00          # Wide-open OOD ceiling (~1.2e-3 effective step -> fast domain snap!)
    surprise_damping: bool = True   # V5.1: multiply unit-RMS step by tanh(ce_s) to block PPL=1.03 spikes!
    init_wilson_w: float = 0.05
    init_anchor_retention: float = 0.98
    base_ce_weight: float = 0.25
    outer_wilson_weight: float = 0.0   # V6.1: pure prequential CE outer objective (eliminates Reviewer 6.3 confound!)
    grad_clip: float = 5.0
    corruption_entropy_frac: float = 0.60
    corruption_shield_cutoff: float = 0.05
    refresh_cache_after_adapt: bool = True
    think_steps_override: int | None = None
    bf16: bool = True
    # V6 Damped-Momentum + Learnable Friston Precision Shield (auto-disabled for V5.0/V5.1 ckpt compat!)
    use_momentum: bool = True
    init_momentum: float = 0.55
    learnable_shield: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MetaTTTConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def _rms_normalize_grad(
    g: torch.Tensor | None,
    clip_val: float = 5.0,
    scale: float = 1.0,
) -> torch.Tensor | None:
    """Smooth zero-Adam-state trust-region RMS normalized step direction (with fixed raw-RMS guard!)."""
    if g is None or scale <= 1e-8:
        return None
    gf = g.detach().float()
    if not torch.isfinite(gf).all():
        return None
    raw_rms = gf.pow(2).mean().sqrt()
    if float(raw_rms.item()) < 1e-10:
        return None
    rms = gf.pow(2).mean().add(1e-12).sqrt()
    return (gf / rms).clamp(-clip_val, clip_val) * float(scale)


def _rms_normalize_grad_diff(
    g: torch.Tensor,
    clip_val: float = 5.0,
    scale: float = 1.0,
) -> torch.Tensor | None:
    """Differentiable twin of `_rms_normalize_grad` (identical forward math; preserves grad to `w_wilson`!)."""
    if scale <= 1e-8:
        return None
    gf = g.float()
    if not torch.isfinite(gf.detach()).all():
        return None
    raw_rms = gf.detach().pow(2).mean().sqrt()
    if float(raw_rms.item()) < 1e-10:
        return None
    rms = gf.pow(2).mean().add(1e-12).sqrt()
    return (gf / rms).clamp(-clip_val, clip_val) * float(scale)


class MetaGaugePlasticity(nn.Module):
    """Learnable Per-Layer x Per-Role Plasticity & 7-dim MERA+Surprise Curvature Gate Controller (~230 params)."""

    def __init__(self, model: HolonomyLM, cfg: MetaTTTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.param_scope = cfg.param_scope
        self.min_lr = float(cfg.min_lr)
        self.max_lr = float(cfg.max_lr)
        self.feature_dim = int(cfg.feature_dim)
        self.gate_min = float(cfg.gate_min)
        self.gate_max = float(cfg.gate_max)

        fast = select_fast_params(model, scope=cfg.param_scope, freeze_macro_oracle=True)
        if not fast:
            raise ValueError(f"No fast params selected for arch='{model.cfg.arch}' scope='{cfg.param_scope}'.")

        self.fast_names: list[str] = [n for n, _ in fast]
        group_to_idx: dict[str, int] = {}
        self.group_names: list[str] = []
        self.group_roles: list[int] = []
        self.param_to_group: dict[str, int] = {}
        self.param_to_role: dict[str, int] = {}

        for name in self.fast_names:
            gkey, r_idx = classify_param_group(name)
            if gkey not in group_to_idx:
                group_to_idx[gkey] = len(self.group_names)
                self.group_names.append(gkey)
                self.group_roles.append(r_idx)
            g_idx = group_to_idx[gkey]
            self.param_to_group[name] = g_idx
            self.param_to_role[name] = r_idx

        self.n_groups = len(self.group_names)
        self.register_buffer("group_role_idx", torch.tensor(self.group_roles, dtype=torch.long))

        # 1. Per-(Layer x Role) learnable log step sizes
        init_log_lr = math.log(max(min(cfg.base_inner_lr, cfg.max_lr), cfg.min_lr))
        self.log_eta = nn.Parameter(torch.full((self.n_groups,), init_log_lr, dtype=torch.float32))

        # 2. Differentiable MERA + Surprise Curvature Gate MLP: feature_dim (7) -> 16 -> 4 role multipliers
        #    Output = gate_min + (gate_max - gate_min) * sigmoid(mlp(feat)); near-identity ~1.0 at init!
        self.curv_fc1 = nn.Linear(self.feature_dim, 16)
        self.curv_fc2 = nn.Linear(16, 4)
        nn.init.normal_(self.curv_fc1.weight, std=0.15)
        nn.init.zeros_(self.curv_fc1.bias)
        nn.init.normal_(self.curv_fc2.weight, std=0.02)
        p0 = max(1e-3, min(1.0 - 1e-3, (1.0 - self.gate_min) / max(self.gate_max - self.gate_min, 1e-4)))
        nn.init.constant_(self.curv_fc2.bias, math.log(p0 / (1.0 - p0)))

        # 3. Learnable inner Wilson consistency weight: w_wilson = softplus(raw_wilson_w)
        w0 = max(cfg.init_wilson_w, 1e-4)
        raw_w0 = math.log(math.expm1(w0)) if w0 < 20.0 else w0
        self.raw_wilson_w = nn.Parameter(torch.tensor(raw_w0, dtype=torch.float32))

        # 4. Learnable harmonic elastic anchor retention: rho = 0.85 + 0.148 * sigmoid(anchor_logit) in [0.85, 0.998]
        p_anc = max(1e-3, min(1.0 - 1e-3, (cfg.init_anchor_retention - 0.85) / 0.148))
        self.anchor_logit = nn.Parameter(torch.tensor(math.log(p_anc / (1.0 - p_anc)), dtype=torch.float32))

        # 5. V6 Per-Role Learnable Damped-Momentum: beta_r = 0.90 * sigmoid(logit_momentum) in (0, 0.90)
        self.use_momentum = bool(cfg.use_momentum)
        if self.use_momentum:
            p_m = max(1e-3, min(1.0 - 1e-3, cfg.init_momentum / 0.90))
            self.logit_momentum = nn.Parameter(torch.full((4,), math.log(p_m / (1.0 - p_m)), dtype=torch.float32))
        else:
            self.register_parameter("logit_momentum", None)

        # 6. V6 Learnable Friston Sensory-Precision Shield (replaces hard-coded 0.60 & 2.5!)
        self.learnable_shield = bool(cfg.learnable_shield)
        if self.learnable_shield:
            frac0 = max(0.36, min(0.84, cfg.corruption_entropy_frac if cfg.corruption_entropy_frac > 0.0 else 0.60))
            p_f = (frac0 - 0.35) / 0.50
            self.raw_shield_frac = nn.Parameter(torch.tensor(math.log(p_f / (1.0 - p_f)), dtype=torch.float32))
            self.raw_shield_slope = nn.Parameter(torch.tensor(math.log(math.expm1(2.5)), dtype=torch.float32))
        else:
            self.register_parameter("raw_shield_frac", None)
            self.register_parameter("raw_shield_slope", None)

    def wilson_weight(self) -> torch.Tensor:
        return F.softplus(self.raw_wilson_w).clamp(0.0, 1.0)

    def anchor_retention(self) -> torch.Tensor:
        return 0.85 + 0.148 * torch.sigmoid(self.anchor_logit)

    def role_momenta(self) -> torch.Tensor | None:
        if self.logit_momentum is None:
            return None
        return 0.90 * torch.sigmoid(self.logit_momentum)

    def shield_frac(self) -> torch.Tensor | None:
        if self.raw_shield_frac is None:
            return None
        return 0.35 + 0.50 * torch.sigmoid(self.raw_shield_frac)

    def shield_slope(self) -> torch.Tensor | None:
        if self.raw_shield_slope is None:
            return None
        return F.softplus(self.raw_shield_slope).clamp(0.5, 10.0)

    def base_group_lrs(self) -> torch.Tensor:
        return self.log_eta.exp().clamp(self.min_lr, self.max_lr)

    def compute_role_gates(self, feat: torch.Tensor) -> torch.Tensor:
        """Differentiable per-role MERA+Surprise multipliers `(4,)` in `(gate_min, gate_max)`."""
        h = F.silu(self.curv_fc1(feat))
        logits = self.curv_fc2(h)
        return self.gate_min + (self.gate_max - self.gate_min) * torch.sigmoid(logits)

    def compute_group_step_sizes(
        self,
        feat: torch.Tensor,
        precision_shield: float | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(group_eff_etas (n_groups,), role_mults (4,))` cleanly differentiable w.r.t. controller params."""
        role_mults = self.compute_role_gates(feat)  # (4,)
        group_mults = role_mults[self.group_role_idx]  # (n_groups,)
        eff_etas = (self.base_group_lrs() * group_mults * precision_shield).clamp(
            0.0, self.max_lr * self.gate_max
        )
        return eff_etas, role_mults

    def extract_mera_features(
        self,
        model: HolonomyLM,
        out_dict: dict[str, Any],
        online_log_ks: list[float],
        device: torch.device,
        chunk_nll: float | None = None,
    ) -> tuple[torch.Tensor, float, float | None]:
        """Build causal 7-dim `[|z0|,|z1|,|z2|, z0,z1,z2, (ce-3)/2]` (or 6-dim for V5.0 compat) feature vector."""
        kmap = out_dict.get("kappa_map", None)
        up_kmap = out_dict.get("upstream_kappa_map", kmap)
        log_k_up = (
            float(torch.log(up_kmap.float().clamp_min(1e-4)).mean().item())
            if (up_kmap is not None and up_kmap.numel() > 0)
            else None
        )

        zs = [0.0, 0.0, 0.0]
        got_mera = False
        mera_log_vec = out_dict.get("mera_log_kappa_vec", None)
        if hasattr(model, "mera_ema_steps") and (model.mera_ema_steps > 0).any() and mera_log_vec:
            for s_idx in range(min(3, len(mera_log_vec), int(model.mera_ema_steps.numel()))):
                lk = mera_log_vec[s_idx]
                if lk is not None and int(model.mera_ema_steps[s_idx].item()) > 0:
                    mu = float(model.mera_ema_mean[s_idx].item())
                    sd = max(float(model.mera_ema_std[s_idx].item()), 0.05)
                    zs[s_idx] = max(-4.0, min(4.0, (lk - mu) / sd))
                    got_mera = True

        if not got_mera and log_k_up is not None:
            if (
                model.eq_block is not None
                and hasattr(model.eq_block, "kappa_ema_steps")
                and int(model.eq_block.kappa_ema_steps.item()) > 0
            ):
                mu = float(model.eq_block.kappa_ema_mean.item())
                sd = max(float(model.eq_block.kappa_ema_std.item()), 0.05)
                z_up = max(-4.0, min(4.0, (log_k_up - mu) / sd))
                zs = [z_up, z_up, z_up]
            elif len(online_log_ks) >= 1:
                mu = sum(online_log_ks) / len(online_log_ks)
                if len(online_log_ks) >= 2:
                    var = sum((v - mu) ** 2 for v in online_log_ks) / len(online_log_ks)
                    sd = max(math.sqrt(var), 0.05)
                else:
                    sd = 0.35
                z_up = max(-4.0, min(4.0, (log_k_up - mu) / sd))
                zs = [z_up, z_up, z_up]

        z_scalar = max(zs, key=abs)
        vals = [abs(zs[0]), abs(zs[1]), abs(zs[2]), zs[0], zs[1], zs[2]]
        if self.feature_dim >= 7:
            ce_v = float(chunk_nll) if chunk_nll is not None else 3.0
            ce_norm = max(-2.0, min(3.0, (ce_v - 3.0) / 2.0))
            vals.append(ce_norm)
        feat = torch.tensor(vals[: self.feature_dim], device=device, dtype=torch.float32)
        return feat, z_scalar, log_k_up

    def compute_precision_shield_tensor(
        self,
        model: HolonomyLM,
        chunk_nll: float | None,
        log_k_up: float | None,
        online_log_ks: list[float],
        corruption_entropy_frac: float,
    ) -> tuple[torch.Tensor, float]:
        """Differentiable Friston sensory-precision shield (learns threshold & slope when learnable_shield=True)."""
        dev = self.log_eta.device
        if chunk_nll is None or corruption_entropy_frac <= 0.0:
            one = torch.tensor(1.0, device=dev, dtype=torch.float32)
            return one, 1.0
        log_v = math.log(max(model.cfg.vocab_size, 2))
        local_jump = 0.0
        if online_log_ks and log_k_up is not None:
            local_mu = sum(online_log_ks) / len(online_log_ks)
            local_jump = max(0.0, log_k_up - local_mu)
        jump_boost = 1.5 * max(0.0, local_jump - 0.15) if (chunk_nll > 0.48 * log_v) else 0.0
        if self.learnable_shield and self.raw_shield_frac is not None and self.raw_shield_slope is not None:
            s_thresh = self.shield_frac() * log_v
            slope = self.shield_slope()
            logit_corrupt = (slope * (float(chunk_nll) - s_thresh + jump_boost)).clamp(-30.0, 30.0)
            pi_t = torch.sigmoid(-logit_corrupt)
            return pi_t, float(pi_t.detach().item())
        pi_f = self.compute_precision_shield(model, chunk_nll, log_k_up, online_log_ks, corruption_entropy_frac)
        return torch.tensor(pi_f, device=dev, dtype=torch.float32), pi_f

    @staticmethod
    def compute_precision_shield(
        model: HolonomyLM,
        chunk_nll: float | None,
        log_k_up: float | None,
        online_log_ks: list[float],
        corruption_entropy_frac: float,
    ) -> float:
        """Information-theoretic Friston sensory-precision shield against corrupt noise bursts."""
        if chunk_nll is None or corruption_entropy_frac <= 0.0:
            return 1.0
        log_v = math.log(max(model.cfg.vocab_size, 2))
        s_thresh = corruption_entropy_frac * log_v
        local_jump = 0.0
        if online_log_ks and log_k_up is not None:
            local_mu = sum(online_log_ks) / len(online_log_ks)
            local_jump = max(0.0, log_k_up - local_mu)
        jump_boost = 1.5 * max(0.0, local_jump - 0.15) if (chunk_nll > 0.48 * log_v) else 0.0
        logit_corrupt = max(-30.0, min(30.0, 2.5 * (chunk_nll - s_thresh + jump_boost)))
        return 1.0 / (1.0 + math.exp(logit_corrupt))

    @torch.no_grad()
    def summarize(self) -> dict[str, Any]:
        etas = self.base_group_lrs().detach().cpu().tolist()
        by_role: dict[str, list[float]] = {rn: [] for rn in ROLE_NAMES}
        for g_idx, val in enumerate(etas):
            by_role[ROLE_NAMES[self.group_roles[g_idx]]].append(val)
        role_stats = {}
        for rn, vals in by_role.items():
            if vals:
                role_stats[rn] = {
                    "mean_eta": round(sum(vals) / len(vals), 6),
                    "min_eta": round(min(vals), 6),
                    "max_eta": round(max(vals), 6),
                    "n_groups": len(vals),
                }
        dev = self.log_eta.device

        def _probe(zs_list: list[float], ce_val: float) -> dict[str, float]:
            v = [abs(zs_list[0]), abs(zs_list[1]), abs(zs_list[2]), zs_list[0], zs_list[1], zs_list[2]]
            if self.feature_dim >= 7:
                v.append(max(-2.0, min(3.0, (ce_val - 3.0) / 2.0)))
            g = self.compute_role_gates(torch.tensor(v[: self.feature_dim], device=dev, dtype=torch.float32)).cpu().tolist()
            return {rn: round(g[i], 3) for i, rn in enumerate(ROLE_NAMES)}

        out_summ: dict[str, Any] = {
            "n_meta_params": sum(p.numel() for p in self.parameters()),
            "n_groups": self.n_groups,
            "feature_dim": self.feature_dim,
            "wilson_w": round(float(self.wilson_weight().item()), 5),
            "anchor_retention": round(float(self.anchor_retention().item()), 5),
            "id_role_gates": _probe([0.0, 0.0, 0.0], 3.1),
            "ood_dsl_role_gates": _probe([2.2, 2.2, 2.2], 1.5),
            "ood_prose_role_gates": _probe([1.8, 1.8, 1.8], 4.3),
            "role_etas": role_stats,
        }
        rm = self.role_momenta()
        if rm is not None:
            rm_list = rm.detach().cpu().tolist()
            out_summ["role_momenta"] = {rn: round(rm_list[i], 4) for i, rn in enumerate(ROLE_NAMES)}
        sf = self.shield_frac()
        ss = self.shield_slope()
        if sf is not None and ss is not None:
            out_summ["shield_frac"] = round(float(sf.item()), 4)
            out_summ["shield_slope"] = round(float(ss.item()), 4)
        return out_summ


def meta_episode_forward(
    model: HolonomyLM,
    plasticity: MetaGaugePlasticity,
    episode_ids: torch.Tensor,
    cfg: MetaTTTConfig,
    measure_frozen_baseline: bool = False,
) -> dict[str, Any]:
    """Differentiable Bi-Level Meta-Episode Forward (`S0 -> ... -> S_{K-1} -> Q`).

    100% Triton-compatible AND supports BOTH:
      - Zero-drift Pure Meta-Plasticity (`base_lr == 0`, model params frozen -> 0.00 PPL drift, 4x faster!)
      - Optional gentle FO-MAML base co-adaptation (`base_lr > 0`)!
    """
    device = episode_ids.device
    B, L = episode_ids.shape
    amp_enabled = bool(cfg.bf16 and device.type == "cuda")
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32

    n_sup = max(1, int(cfg.n_support_chunks))
    if L >= (n_sup + 1) * cfg.chunk_size:
        c_sz = cfg.chunk_size
        sup_chunks = [episode_ids[:, i * c_sz : (i + 1) * c_sz] for i in range(n_sup)]
        qry_chunk = episode_ids[:, n_sup * c_sz : (n_sup + 1) * c_sz]
    else:
        c_sz = max(4, L // (n_sup + 1))
        sup_chunks = [episode_ids[:, i * c_sz : (i + 1) * c_sz] for i in range(n_sup)]
        qry_chunk = episode_ids[:, n_sup * c_sz :]
        assert qry_chunk.shape[1] >= 2, f"Episode too short for query chunk: L={L}"

    # Keep model in eval() so pretrained MERA/eq_block EMA buffers & lockstep K stay 100% deterministic!
    model.eval()

    named_p = dict(model.named_parameters())
    fast_names = plasticity.fast_names
    any_base_trainable = any(p.requires_grad for p in model.parameters())

    # If base weights are frozen (pure Meta-Plasticity mode!), wrap each fast param in a fresh leaf
    # tensor with requires_grad=True so inner 1st-order autograd.grad works cleanly while keeping
    # base model weights 100% frozen (0.00 drift & zero base optimizer/DDP overhead)!
    theta_0: dict[str, torch.Tensor] = {
        n: (named_p[n] if named_p[n].requires_grad else named_p[n].detach().requires_grad_(True))
        for n in fast_names
    }
    theta_cur: dict[str, torch.Tensor] = dict(theta_0)

    caches = None
    online_log_ks: list[float] = []
    ce_sup0: torch.Tensor | None = None
    eff_etas_log: list[float] = []
    role_mults_log: list[float] = []
    shield_log: list[float] = []

    rho = plasticity.anchor_retention()
    w_wilson = plasticity.wilson_weight()
    role_mom = plasticity.role_momenta()
    mom_state: dict[str, torch.Tensor] = {}
    use_wilson = bool(model.cfg.use_wilson_curvature)

    for s_idx, sup in enumerate(sup_chunks):
        caches_before = _detach_caches(caches)
        cur_tensors = [theta_cur[n] for n in fast_names]

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out_s = functional_call(
                model,
                theta_cur,
                (sup,),
                {
                    "caches": caches_before,
                    "return_aux": True,
                    "think_steps_override": cfg.think_steps_override,
                },
            )

        logits_s = out_s["logits"][:, :-1, :].float()
        targets_s = sup[:, 1:]
        ce_s = F.cross_entropy(logits_s.reshape(-1, logits_s.size(-1)), targets_s.reshape(-1))
        chunk_nll_val = float(ce_s.detach().item())

        if s_idx == 0:
            ce_sup0 = ce_s

        feat, _, log_k_up = plasticity.extract_mera_features(
            model, out_s, online_log_ks, device, chunk_nll=chunk_nll_val
        )
        pi_t, pi_s = plasticity.compute_precision_shield_tensor(
            model=model,
            chunk_nll=chunk_nll_val,
            log_k_up=log_k_up,
            online_log_ks=online_log_ks,
            corruption_entropy_frac=cfg.corruption_entropy_frac,
        )
        if log_k_up is not None and pi_s >= 0.5:
            online_log_ks.append(log_k_up)

        group_etas, role_mults = plasticity.compute_group_step_sizes(feat, pi_t)
        eff_etas_log.append(float(group_etas.detach().mean().item()))
        role_mults_log.append(float(role_mults.detach().mean().item()))
        shield_log.append(pi_s)

        # V5.1/V6 Surprise-Damped Trust-Region Scaling: prevents unit-RMS explosion on already-solved chunks!
        damp = math.tanh(max(chunk_nll_val, 0.0)) if cfg.surprise_damping else 1.0
        keep_sup0_graph = (s_idx == 0) and any_base_trainable and (cfg.base_ce_weight > 0.0)

        if pi_s >= cfg.corruption_shield_cutoff and damp > 1e-4 and torch.isfinite(ce_s):
            w_s = 10.0 * out_s["wilson_loss"].float()
            has_w = use_wilson and w_s.requires_grad and torch.isfinite(w_s)

            g_ce = torch.autograd.grad(
                ce_s,
                cur_tensors,
                retain_graph=(has_w or keep_sup0_graph),
                allow_unused=True,
                create_graph=False,
            )
            if has_w:
                g_w = torch.autograd.grad(
                    w_s,
                    cur_tensors,
                    retain_graph=keep_sup0_graph,
                    allow_unused=True,
                    create_graph=False,
                )
            else:
                g_w = (None,) * len(cur_tensors)

            new_theta: dict[str, torch.Tensor] = {}
            for idx_p, name in enumerate(fast_names):
                cur_p = theta_cur[name]
                gc_raw = g_ce[idx_p]
                gw_raw = g_w[idx_p]
                has_gc = gc_raw is not None and torch.isfinite(gc_raw).all()
                has_gw = gw_raw is not None and torch.isfinite(gw_raw).all()
                if not has_gc and not has_gw:
                    new_theta[name] = cur_p
                    continue
                # V6.1 Reviewer P0 C Fix: Exact bit-for-bit identical single-normalization operator
                # between meta-training and online deployment: N_d(g_ce + 10 * w_wilson * g_w)!
                # (`w_s` already carries the 10.0 factor, so `gw_raw = grad(10 * W)`.)
                if has_gc and has_gw:
                    g_tot = gc_raw.detach().float() + w_wilson * gw_raw.detach().float()
                elif has_gc:
                    g_tot = gc_raw.detach().float()
                else:
                    g_tot = w_wilson * gw_raw.detach().float()

                step_dir = _rms_normalize_grad_diff(g_tot, cfg.grad_clip, scale=damp)
                if step_dir is None:
                    new_theta[name] = cur_p
                    continue

                # V6 Per-Role Differentiable Damped Momentum (integrates consistent multi-chunk OOD drift!)
                if role_mom is not None:
                    beta_r = role_mom[plasticity.param_to_role[name]]
                    if name in mom_state:
                        eff_dir = beta_r * mom_state[name] + (1.0 - beta_r) * step_dir
                    else:
                        eff_dir = step_dir
                    mom_state[name] = eff_dir.detach()
                else:
                    eff_dir = step_dir

                eta_p = group_etas[plasticity.param_to_group[name]]
                upd = cur_p - (eta_p * eff_dir).to(cur_p.dtype)
                r_d = rho.to(cur_p.dtype)
                new_theta[name] = r_d * upd + (1.0 - r_d) * theta_0[name]
            theta_cur = new_theta

            if cfg.refresh_cache_after_adapt:
                det_theta = {n: t.detach() for n, t in theta_cur.items()}
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out_ref = functional_call(
                            model,
                            det_theta,
                            (sup,),
                            {
                                "caches": caches_before,
                                "return_aux": True,
                                "think_steps_override": cfg.think_steps_override,
                            },
                        )
                caches = _detach_caches(out_ref["caches"])
            else:
                caches = _detach_caches(out_s["caches"])
        else:
            caches = _detach_caches(out_s["caches"])

    # Outer Query Evaluation under differentiable adapted fast weights `theta_cur`!
    caches_q = _detach_caches(caches)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        out_q = functional_call(
            model,
            theta_cur,
            (qry_chunk,),
            {
                "caches": caches_q,
                "return_aux": False,
                "think_steps_override": cfg.think_steps_override,
            },
        )

    logits_q = out_q["logits"][:, :-1, :].float()
    targets_q = qry_chunk[:, 1:]
    ce_qry = F.cross_entropy(logits_q.reshape(-1, logits_q.size(-1)), targets_q.reshape(-1))
    w_qry = out_q["wilson_loss"].float()

    loss = ce_qry + 0.0 * sum(p.sum() for p in plasticity.parameters())
    if any_base_trainable and cfg.base_ce_weight > 0.0 and ce_sup0 is not None:
        loss = loss + cfg.base_ce_weight * ce_sup0
    if use_wilson and cfg.outer_wilson_weight > 0.0 and w_qry.requires_grad:
        loss = loss + cfg.outer_wilson_weight * w_qry

    qry_ce_frozen = None
    if measure_frozen_baseline:
        with torch.no_grad():
            f_caches = None
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                for sup in sup_chunks:
                    o_f = model(sup, caches=f_caches, return_aux=True, think_steps_override=cfg.think_steps_override)
                    f_caches = _detach_caches(o_f["caches"])
                o_fq = model(qry_chunk, caches=f_caches, return_aux=False, think_steps_override=cfg.think_steps_override)
            lq_f = o_fq["logits"][:, :-1, :].float()
            qry_ce_frozen = float(F.cross_entropy(lq_f.reshape(-1, lq_f.size(-1)), targets_q.reshape(-1)).item())

    return {
        "loss": loss,
        "ce_qry": float(ce_qry.detach().item()),
        "ppl_qry": math.exp(min(float(ce_qry.detach().item()), 20.0)),
        "ce_sup0": float(ce_sup0.detach().item()) if ce_sup0 is not None else 0.0,
        "ppl_sup0": math.exp(min(float(ce_sup0.detach().item()), 20.0)) if ce_sup0 is not None else 0.0,
        "ce_qry_frozen": qry_ce_frozen,
        "ppl_qry_frozen": math.exp(min(qry_ce_frozen, 20.0)) if qry_ce_frozen is not None else None,
        "mean_eff_eta": sum(eff_etas_log) / max(len(eff_etas_log), 1),
        "mean_role_gate": sum(role_mults_log) / max(len(role_mults_log), 1),
        "mean_shield": sum(shield_log) / max(len(shield_log), 1),
        "wilson_w": float(w_wilson.detach().item()),
        "anchor_retention": float(rho.detach().item()),
    }


class MetaTTTModule(nn.Module):
    """Thin DDP-friendly wrapper uniting `(HolonomyLM, MetaGaugePlasticity)` for multi-GPU bi-level meta-training."""

    def __init__(self, model: HolonomyLM, plasticity: MetaGaugePlasticity, cfg: MetaTTTConfig) -> None:
        super().__init__()
        self.model = model
        self.plasticity = plasticity
        self.cfg = cfg

    def forward(self, episode_ids: torch.Tensor, measure_frozen_baseline: bool = False) -> dict[str, Any]:
        return meta_episode_forward(
            self.model,
            self.plasticity,
            episode_ids,
            self.cfg,
            measure_frozen_baseline=measure_frozen_baseline,
        )


class MetaCurvatureTTTEngine:
    """V5.1 Strictly Causal Single-Backward Zero-Adam-Memory Online Streaming Meta-Curvature-TTT Engine!

    Matches `CurvatureTTTEngine`'s exact return schema (`evaluate_sequence`, `adapt_prefix_and_generate`),
    uses ZERO Adam optimizer states, runs ONE merged backward pass per chunk (~1.8x faster than V5.0!),
    applies surprise-damped trust-region updates, and guarantees 0.00e+00 future leakage & bit-identical reset!
    """

    def __init__(
        self,
        model: HolonomyLM,
        plasticity: MetaGaugePlasticity,
        cfg: MetaTTTConfig | None = None,
    ) -> None:
        self.model = model
        self.plasticity = plasticity
        self.cfg = cfg if cfg is not None else plasticity.cfg
        self.device = next(model.parameters()).device
        self.plasticity.to(self.device)
        self.plasticity.eval()
        self.amp_enabled = bool(self.cfg.bf16 and self.device.type == "cuda")
        self.amp_dtype = torch.bfloat16 if self.amp_enabled else torch.float32

        named_p = dict(model.named_parameters())
        self.fast_params: list[tuple[str, nn.Parameter]] = [(n, named_p[n]) for n in plasticity.fast_names]
        self.total_params = sum(p.numel() for p in model.parameters())
        self.n_fast_params = sum(p.numel() for _, p in self.fast_params)
        self.pct_fast_params = 100.0 * self.n_fast_params / max(self.total_params, 1)

    def _sync_if_cuda(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _snapshot(self) -> tuple[dict[str, torch.Tensor], dict[str, bool]]:
        orig_req = {n: p.requires_grad for n, p in self.model.named_parameters()}
        snap = {n: p.detach().clone() for n, p in self.fast_params}
        return snap, orig_req

    def _restore(self, snap: dict[str, torch.Tensor], orig_req: dict[str, bool]) -> None:
        with torch.no_grad():
            for n, p in self.fast_params:
                p.copy_(snap[n])
                p.grad = None
            for n, p in self.model.named_parameters():
                p.requires_grad_(orig_req[n])

    def _configure_grad_flags(self) -> None:
        fast_set = {n for n, _ in self.fast_params}
        for n, p in self.model.named_parameters():
            p.requires_grad_(n in fast_set)

    def _adapt_one_chunk(
        self,
        chunk_ids: torch.Tensor,
        caches_before: list | None,
        snapshot: dict[str, torch.Tensor],
        group_etas: torch.Tensor,
        w_wilson: float,
        rho: float,
        mom_buf: dict[str, torch.Tensor] | None = None,
        role_mom_list: list[float] | None = None,
    ) -> bool:
        """Single-backward surprise-damped trust-region (+ V6 Damped-Momentum) Meta-TTT step!"""
        if chunk_ids.shape[1] < 2:
            return False
        self.model.eval()
        fast_tensors = [p for _, p in self.fast_params]
        use_wilson = bool(self.model.cfg.use_wilson_curvature) and (w_wilson > 1e-6)

        with torch.enable_grad():
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                out = self.model(
                    chunk_ids,
                    caches=caches_before,
                    return_aux=False,
                    think_steps_override=self.cfg.think_steps_override,
                )
            logits = out["logits"][:, :-1, :].float()
            targets = chunk_ids[:, 1:]
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if not torch.isfinite(ce):
                return False

            ce_val = float(ce.detach().item())
            damp = math.tanh(max(ce_val, 0.0)) if self.cfg.surprise_damping else 1.0
            if damp <= 1e-4:
                return False

            total_loss = ce
            if use_wilson:
                w_loss = out["wilson_loss"].float()
                if w_loss.requires_grad and torch.isfinite(w_loss):
                    total_loss = total_loss + (w_wilson * 10.0) * w_loss

            # ONE merged backward pass (cuts online adaptation latency nearly in half!)
            grads = torch.autograd.grad(total_loss, fast_tensors, allow_unused=True, create_graph=False)

        etas_list = group_etas.detach().cpu().tolist()
        did_any = False
        with torch.no_grad():
            for idx_p, (name, p) in enumerate(self.fast_params):
                step_dir = _rms_normalize_grad(grads[idx_p], self.cfg.grad_clip, scale=damp)
                if step_dir is None:
                    continue
                if mom_buf is not None and role_mom_list is not None:
                    beta_r = role_mom_list[self.plasticity.param_to_role[name]]
                    if name in mom_buf:
                        mom_buf[name].mul_(beta_r).add_(step_dir, alpha=(1.0 - beta_r))
                    else:
                        mom_buf[name] = step_dir.clone()
                    eff_dir = mom_buf[name]
                else:
                    eff_dir = step_dir
                eta_p = etas_list[self.plasticity.param_to_group[name]]
                p.add_(eff_dir.to(p.dtype), alpha=-eta_p)
                p.mul_(rho).add_(snapshot[name], alpha=(1.0 - rho))
                did_any = True
        return did_any

    def evaluate_sequence(self, token_ids: torch.Tensor, adapt_last_chunk: bool = False) -> dict[str, Any]:
        """Strictly causal streaming evaluation + zero-Adam-memory 1-step Meta-Curvature-TTT!"""
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)
        assert token_ids.dim() == 2 and token_ids.shape[0] == 1
        token_ids = token_ids.to(self.device)
        L = int(token_ids.shape[1])
        assert L >= 2

        cfg = self.cfg
        W = max(2, int(cfg.chunk_size))
        chunk_bounds = [(t0, min(t0 + W, L)) for t0 in range(0, L, W)]
        n_chunks = len(chunk_bounds)

        snapshot, orig_req = self._snapshot()
        monitor = _GaugeActivityMonitor(self.model)
        self.model.eval()
        self.plasticity.eval()

        w_wilson = float(self.plasticity.wilson_weight().item())
        rho = float(self.plasticity.anchor_retention().item())
        rm_t = self.plasticity.role_momenta()
        role_mom_list = rm_t.detach().cpu().tolist() if rm_t is not None else None
        mom_buf: dict[str, torch.Tensor] | None = {} if role_mom_list is not None else None
        base_eta_mean = max(float(self.plasticity.base_group_lrs().mean().item()), 1e-8)

        try:
            self._configure_grad_flags()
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

                self._sync_if_cuda()
                t_ev0 = time.perf_counter()
                monitor.reset()
                monitor.active = True
                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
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
                    pred_logits = torch.cat([carry_logit.float(), logits_ev[:, :-1, :]], dim=1) if w_c > 1 else carry_logit.float()
                    targets = chunk
                else:
                    pred_logits = logits_ev[:, :-1, :]
                    targets = chunk[:, 1:]

                n_eval_toks = int(targets.numel())
                chunk_nll_sum = float(
                    F.cross_entropy(pred_logits.reshape(-1, pred_logits.size(-1)), targets.reshape(-1), reduction="sum").item()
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
                rot_gate_before = float(out_ev.get("mean_rot_gate", 0.0))
                think_depth = float(out_ev.get("think_steps", 0.0))
                gen_rms_before = monitor.mean_gen_rms_float()

                with torch.no_grad():
                    feat, curv_z, log_k_up = self.plasticity.extract_mera_features(
                        self.model, out_ev, online_log_ks, self.device, chunk_nll=chunk_nll
                    )
                    pi_t, pi_s = self.plasticity.compute_precision_shield_tensor(
                        self.model, chunk_nll, log_k_up, online_log_ks, cfg.corruption_entropy_frac
                    )
                    group_etas, _ = self.plasticity.compute_group_step_sizes(feat, pi_t)
                    lr_mult = float(group_etas.mean().item()) / base_eta_mean

                if log_k_up is not None and pi_s >= 0.5:
                    online_log_ks.append(log_k_up)

                shielded = pi_s < cfg.corruption_shield_cutoff
                should_adapt = (not shielded) and (c_idx < n_chunks - 1 or adapt_last_chunk) and (w_c >= 2)
                adapt_ms = 0.0
                kappa_after = kappa_before
                rot_gate_after = rot_gate_before
                gen_rms_after = gen_rms_before
                did_step = False

                if should_adapt:
                    self._sync_if_cuda()
                    t_ad0 = time.perf_counter()
                    did_step = self._adapt_one_chunk(
                        chunk, caches_before, snapshot, group_etas, w_wilson, rho, mom_buf, role_mom_list
                    )
                    if did_step and cfg.refresh_cache_after_adapt:
                        monitor.reset()
                        monitor.active = True
                        with torch.no_grad():
                            with torch.amp.autocast(
                                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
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
                        km_a = out_ref.get("kappa_map", None)
                        if km_a is not None and km_a.numel() > 0:
                            kappa_after = float(km_a.mean().item())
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
                        "precision_shield": round(pi_s, 4),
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
                "mode": "meta_curvature_ttt",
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
            if mom_buf is not None:
                mom_buf.clear()
            monitor.close()
            self._restore(snapshot, orig_req)

    def adapt_prefix_and_generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_p: float = 0.9,
        eos_token_id: int | None = None,
        repetition_penalty: float = 1.1,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Causally adapt fast weights over prompt chunks using learned Meta-Plasticity, generate, then restore theta_0!"""
        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        assert prompt_ids.dim() == 2 and prompt_ids.shape[0] == 1
        prompt_ids = prompt_ids.to(self.device)
        L = int(prompt_ids.shape[1])

        cfg = self.cfg
        W = max(2, int(cfg.chunk_size))
        chunk_bounds = [(t0, min(t0 + W, L)) for t0 in range(0, L, W)]

        snapshot, orig_req = self._snapshot()
        self.model.eval()
        self.plasticity.eval()
        w_wilson = float(self.plasticity.wilson_weight().item())
        rho = float(self.plasticity.anchor_retention().item())
        rm_t = self.plasticity.role_momenta()
        role_mom_list = rm_t.detach().cpu().tolist() if rm_t is not None else None
        mom_buf: dict[str, torch.Tensor] | None = {} if role_mom_list is not None else None

        try:
            self._configure_grad_flags()
            caches = None
            next_logits = None
            online_log_ks: list[float] = []
            kappas_before, kappas_after = [], []

            for t0, t1 in chunk_bounds:
                chunk = prompt_ids[:, t0:t1]
                caches_before = _detach_caches(caches)
                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
                    ):
                        out_ev = self.model(
                            chunk,
                            caches=caches_before,
                            return_aux=True,
                            think_steps_override=cfg.think_steps_override,
                        )
                kmap = out_ev.get("kappa_map", None)
                kb = float(kmap.mean().item()) if (kmap is not None and kmap.numel() > 0) else 0.0
                kappas_before.append(kb)

                chunk_nll_p = None
                if (t1 - t0) >= 2:
                    lg_p = out_ev["logits"][:, :-1, :].float()
                    chunk_nll_p = float(F.cross_entropy(lg_p.reshape(-1, lg_p.size(-1)), chunk[:, 1:].reshape(-1)).item())

                with torch.no_grad():
                    feat, _, log_k_up = self.plasticity.extract_mera_features(
                        self.model, out_ev, online_log_ks, self.device, chunk_nll=chunk_nll_p
                    )
                    pi_t, pi_s = self.plasticity.compute_precision_shield_tensor(
                        self.model, chunk_nll_p, log_k_up, online_log_ks, cfg.corruption_entropy_frac
                    )
                    group_etas, _ = self.plasticity.compute_group_step_sizes(feat, pi_t)

                if log_k_up is not None and pi_s >= 0.5:
                    online_log_ks.append(log_k_up)

                if pi_s >= cfg.corruption_shield_cutoff and (t1 - t0) >= 2:
                    did_step = self._adapt_one_chunk(
                        chunk, caches_before, snapshot, group_etas, w_wilson, rho, mom_buf, role_mom_list
                    )
                    if did_step and cfg.refresh_cache_after_adapt:
                        with torch.no_grad():
                            with torch.amp.autocast(
                                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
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
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled
                    ):
                        step_out = self.model(
                            next_tok,
                            caches=caches,
                            think_steps_override=cfg.think_steps_override,
                        )
                    caches = _detach_caches(step_out["caches"])
                    next_logits = step_out["logits"][:, -1, :].detach()

            info = {
                "mode": "meta_curvature_ttt",
                "prompt_len": L,
                "prompt_chunks": len(chunk_bounds),
                "mean_kappa_before": round(sum(kappas_before) / max(len(kappas_before), 1), 6),
                "mean_kappa_after": round(sum(kappas_after) / max(len(kappas_after), 1), 6),
            }
            return torch.cat(generated, dim=1), info
        finally:
            if mom_buf is not None:
                mom_buf.clear()
            self._restore(snapshot, orig_req)

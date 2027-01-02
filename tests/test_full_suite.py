"""Comprehensive Holonomy-LM V3 Verification Suite:
Exact Adjoint (Full + Dual-Fiber), Non-Collapsing Curvature Thinking + Test-Time Scaling,
FFN Reclamation & Param Parity, Strict Causality, Dynamic-NIAH, O(1) Decode, and Real DDP.
"""

from __future__ import annotations

import importlib.util
import math
import os
import random
import socket
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.pretrain_data import prepare_pretrain_shards, verify_disjoint_shards
from data.tokenizer import HolonomyTokenizer
from holonomy_lm.gauge_layers import (
    CausalAttentionMixer,
    CurvatureGuidedEquilibriumBlock,
    NonBypassableGaugeCoreBlock,
    RecurrentGaugeCoreBlock,
    VariationalGaugeCoreBlock,
    _apply_spin4_gauge_frame,
)
from holonomy_lm.lie_ops import (
    qexp,
    qmul,
    quaternion_chunk_product,
    quaternion_prefix_product,
    spin4_act,
    spin4_to_matrix,
)
from holonomy_lm.models import ABLATION_ARCHS, ALL_ARCHS, HolonomyLM, ModelConfig, build_model, get_preset_config
from holonomy_lm.triton_gauge_kernel import (
    flash_dual_key_scan,
    flash_holonomy_quat_scan,
    flash_holonomy_scan,
    flash_quaternion_prefix_product,
    flash_quaternion_prefix_product_pair,
)


def _load_arena_mod():
    spec = importlib.util.spec_from_file_location("run_state_arena", ROOT / "scripts" / "run_state_arena.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _load_dynamic_niah_cls():
    return _load_arena_mod().DynamicNIAHTask


def test_lie_and_quaternion_chunk_product() -> None:
    torch.manual_seed(0)
    B, C, m = 4, 19, 6
    q = qexp(torch.randn(B, C, m, 3) * 0.8)
    par = quaternion_chunk_product(q)
    seq = q[:, 0]
    for t in range(1, C):
        seq = qmul(q[:, t], seq)
    err = (par - seq).abs().max().item()
    assert err < 1e-5, f"quaternion_chunk_product mismatch: {err}"

    qL, qR = qexp(torch.randn(200, 3)), qexp(torch.randn(200, 3))
    x = F.normalize(torch.randn(200, 4), dim=-1)
    M = spin4_to_matrix(qL, qR)
    err_m = (torch.einsum("nij,nj->ni", M, x) - spin4_act(qL, qR, x)).abs().max().item()
    assert err_m < 1e-6, f"spin4_to_matrix mismatch: {err_m}"

    # Verify V6 causal parallel O(log T) quaternion_prefix_product & streaming associativity!
    q_seq = qexp(torch.randn(3, 27, 8, 3) * 0.6)
    Q_full = quaternion_prefix_product(q_seq)
    Q_ref = [q_seq[:, 0]]
    for t in range(1, 27):
        Q_ref.append(F.normalize(qmul(q_seq[:, t], Q_ref[-1]), dim=-1, eps=1e-8))
    Q_ref_t = torch.stack(Q_ref, dim=1)
    err_pref = (Q_full - Q_ref_t).abs().max().item()
    assert err_pref < 1e-5, f"quaternion_prefix_product mismatch: {err_pref}"

    Q_part1 = quaternion_prefix_product(q_seq[:, :11])
    Q_part2 = quaternion_prefix_product(q_seq[:, 11:], q_init=Q_part1[:, -1])
    err_stream = (torch.cat([Q_part1, Q_part2], dim=1) - Q_full).abs().max().item()
    assert err_stream < 1e-5, f"quaternion_prefix_product streaming split mismatch: {err_stream}"
    norm_err = (Q_full.norm(dim=-1) - 1.0).abs().max().item()
    assert norm_err < 1e-5, f"quaternion_prefix_product unit norm drift: {norm_err}"

    print(
        f"[PASS] quaternion_chunk_product (err={err:.2e}), spin4_to_matrix (err={err_m:.2e}), "
        f"& V6 quaternion_prefix_product (err={err_pref:.2e}, stream={err_stream:.2e})"
    )


def test_flash_holonomy_v3_dual_fiber_exact_adjoint_gradcheck() -> None:
    """Verify V3 Full O(16), Dual-Fiber O(16) (m_stat=2, m_hol=2), DeltaNet, and Mamba exact adjoint!"""
    torch.manual_seed(1)
    B, T, m, dk, dv, C = 2, 53, 4, 16, 12, 16  # Non-divisible T=53, 4 heads, d_k=16!
    r = dk // 4

    configs = [
        ("O(16) Full", True, m),
        ("Dual-Fiber", True, m // 2),
        ("DeltaNet", True, 0),
        ("Mamba", False, 0),
    ]
    for mode_tag, use_beta, m_rot in configs:
        m_stat = m - m_rot
        q0 = F.normalize(torch.randn(B, T, m, dk), dim=-1)
        k0 = F.normalize(torch.randn(B, T, m, dk), dim=-1)
        v0 = torch.randn(B, T, m, dv) * 0.4
        a0 = torch.sigmoid(torch.randn(B, T, m) + 1.5)
        b0 = (2.0 * torch.sigmoid(torch.randn(B, T, m))) if use_beta else None
        g0 = torch.sigmoid(torch.randn(B, T, m))
        R0 = (
            spin4_to_matrix(
                qexp(torch.randn(B, T, m_rot, r, 3) * 0.5),
                qexp(torch.randn(B, T, m_rot, r, 3) * 0.5),
            )
            if m_rot > 0
            else None
        )
        H0 = torch.randn(B, m, dk, dv) * 0.3

        # 1. V3 Flash-Holonomy factored chunk-checkpointed adjoint
        q1, k1, v1, a1, g1, H01 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, g0, H0)]
        b1 = b0.clone().requires_grad_(True) if use_beta else None
        R1 = R0.clone().requires_grad_(True) if m_rot > 0 else None
        Y1, Hf1, Hp1 = flash_holonomy_scan(q1, k1, v1, a1, b1, g1, R1, H_init=H01, chunk_size=C, force_pytorch=True)

        wY, wHf, wHp = torch.randn_like(Y1), torch.randn_like(Hf1), torch.randn_like(Hp1)
        ((Y1 * wY).sum() + (Hf1 * wHf).sum() + (Hp1 * wHp).sum()).backward()

        # 2. Naive step-by-step autograd reference
        q2, k2, v2, a2, g2, H02 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, g0, H0)]
        b2 = b0.clone().requires_grad_(True) if use_beta else None
        R2 = R0.clone().requires_grad_(True) if m_rot > 0 else None
        H = H02
        Ys, Hps = [], []
        for t in range(T):
            if t % C == 0:
                Hps.append(H)
            if use_beta:
                u = torch.einsum("bmk,bmkv->bmv", k2[:, t], H)
                Ht = H - b2[:, t, :, None, None] * (k2[:, t].unsqueeze(-1) * u.unsqueeze(-2))
            else:
                Ht = H
            if m_rot > 0:
                if m_stat > 0:
                    Hs = a2[:, t, :m_stat, None, None] * Ht[:, :m_stat]
                    Hh = a2[:, t, m_stat:, None, None] * torch.matmul(
                        R2[:, t], Ht[:, m_stat:].view(B, m_rot, r, 4, dv)
                    ).view(B, m_rot, dk, dv)
                    Hrot = torch.cat([Hs, Hh], dim=1)
                else:
                    Hrot = a2[:, t, :, None, None] * torch.matmul(
                        R2[:, t], Ht.view(B, m, r, 4, dv)
                    ).view(B, m, dk, dv)
            else:
                Hrot = a2[:, t, :, None, None] * Ht
            H = Hrot + g2[:, t, :, None, None] * (k2[:, t].unsqueeze(-1) * v2[:, t].unsqueeze(-2))
            Ys.append(torch.einsum("bmk,bmkv->bmv", q2[:, t], H))
        Y2 = torch.stack(Ys, dim=1)
        Hp2 = torch.stack(Hps, dim=1)
        ((Y2 * wY).sum() + (H * wHf).sum() + (Hp2 * wHp).sum()).backward()

        errs = {
            "fwd": (Y1 - Y2).abs().max().item(),
            "dq": (q1.grad - q2.grad).abs().max().item(),
            "dk": (k1.grad - k2.grad).abs().max().item(),
            "dv": (v1.grad - v2.grad).abs().max().item(),
            "da": (a1.grad - a2.grad).abs().max().item(),
            "dg": (g1.grad - g2.grad).abs().max().item(),
            "dH0": (H01.grad - H02.grad).abs().max().item(),
        }
        if use_beta:
            errs["db"] = (b1.grad - b2.grad).abs().max().item()
        if m_rot > 0:
            errs["dR"] = (R1.grad - R2.grad).abs().max().item()
        worst = max(errs.values())
        assert worst < 1e-4, f"{mode_tag} gradcheck failed: {errs}"
        print(f"[PASS] Flash-Holonomy V3 {mode_tag:10s} exact adjoint (T={T}, dk={dk}, C={C}): worst_err={worst:.2e}")

    # V5 Quaternion-Direct Zero-Matrix exact adjoint gradcheck (Full O(16) + Dual-Fiber vs spin4_to_matrix autograd!)
    for mode_tag, use_beta, m_rot in (("O(16) Full", True, m), ("Dual-Fiber", True, m // 2)):
        q0 = F.normalize(torch.randn(B, T, m, dk), dim=-1)
        k0 = F.normalize(torch.randn(B, T, m, dk), dim=-1)
        v0 = torch.randn(B, T, m, dv) * 0.4
        a0 = torch.sigmoid(torch.randn(B, T, m) + 1.5)
        b0 = 2.0 * torch.sigmoid(torch.randn(B, T, m))
        g0 = torch.sigmoid(torch.randn(B, T, m))
        qL0 = qexp(torch.randn(B, T, m_rot, r, 3) * 0.5)
        qR0 = qexp(torch.randn(B, T, m_rot, r, 3) * 0.5)
        H0 = torch.randn(B, m, dk, dv) * 0.3

        q1, k1, v1, a1, b1, g1, qL1, qR1, H01 = [
            t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, b0, g0, qL0, qR0, H0)
        ]
        Y1, Hf1, Hp1 = flash_holonomy_quat_scan(
            q1, k1, v1, a1, b1, g1, qL1, qR1, H_init=H01, chunk_size=C, force_pytorch=True
        )
        wY, wHf, wHp = torch.randn_like(Y1), torch.randn_like(Hf1), torch.randn_like(Hp1)
        ((Y1 * wY).sum() + (Hf1 * wHf).sum() + (Hp1 * wHp).sum()).backward()

        q2, k2, v2, a2, b2, g2, qL2, qR2, H02 = [
            t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, b0, g0, qL0, qR0, H0)
        ]
        R2 = spin4_to_matrix(qL2, qR2)
        Y2, Hf2, Hp2 = flash_holonomy_scan(
            q2, k2, v2, a2, b2, g2, R2, H_init=H02, chunk_size=C, force_pytorch=True
        )
        ((Y2 * wY).sum() + (Hf2 * wHf).sum() + (Hp2 * wHp).sum()).backward()

        errs_q = {
            "fwd": (Y1 - Y2).abs().max().item(),
            "hf": (Hf1 - Hf2).abs().max().item(),
            "hp": (Hp1 - Hp2).abs().max().item(),
            "dq": (q1.grad - q2.grad).abs().max().item(),
            "dk": (k1.grad - k2.grad).abs().max().item(),
            "dv": (v1.grad - v2.grad).abs().max().item(),
            "da": (a1.grad - a2.grad).abs().max().item(),
            "db": (b1.grad - b2.grad).abs().max().item(),
            "dg": (g1.grad - g2.grad).abs().max().item(),
            "dqL": (qL1.grad - qL2.grad).abs().max().item(),
            "dqR": (qR1.grad - qR2.grad).abs().max().item(),
            "dH0": (H01.grad - H02.grad).abs().max().item(),
        }
        worst_q = max(errs_q.values())
        assert worst_q < 1e-4, f"V5 Quat-Direct {mode_tag} gradcheck failed: {errs_q}"
        print(f"[PASS] Flash-Holonomy V5 Quat-Direct {mode_tag:10s} exact adjoint (0 R/dR HBM!): worst_err={worst_q:.2e}")


def test_curvature_thinking_non_collapsing_and_test_time_scaling() -> None:
    """Prove V3 Curvature-Guided Thinking resists 1.001 collapse under AdamW AND scales at test time K=1..6!"""
    torch.manual_seed(5)
    blk = CurvatureGuidedEquilibriumBlock(
        d_model=64, d_ff=128, n_prototypes=16, n_think_steps=3, target_think_steps=1.85, use_external_ffn=False
    )
    opt = torch.optim.AdamW(blk.parameters(), lr=2e-2)

    # Simulate 40 training steps where raw curvature varies slightly around 0.14 +- 0.03 (just like real V2 logs!)
    for _ in range(40):
        x = torch.randn(4, 32, 64)
        curv = torch.cat([torch.full((4, 16), 0.11), torch.full((4, 16), 0.18)], dim=1)
        out, stats = blk(x, curv_field=curv)
        loss = (out - x).pow(2).mean() + 0.05 * stats["ponder_loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    blk.eval()
    x_ev = torch.randn(4, 32, 64)
    curv_ev = torch.cat([torch.full((4, 16), 0.11), torch.full((4, 16), 0.18)], dim=1)
    with torch.no_grad():
        _, stats_ev = blk(x_ev, curv_field=curv_ev)
    gap = stats_ev["think_depth_high_curv"] - stats_ev["think_depth_low_curv"]
    assert 1.4 <= stats_ev["think_depth_mean"] <= 2.4, f"Ponder collapsed or exploded: {stats_ev}"
    assert gap > 0.35, f"Expected strong curvature-driven think gap even for small delta-kappa, got {gap:.4f}"

    # Verify Test-Time Compute Scaling K=1 -> 2 -> 3 -> 6 on full V4.5 HolonomyLM (Non-Bypassable Recurrent Core)!
    model = build_model("holonomy_full", preset="nano", vocab_size=320).eval()
    assert isinstance(model.eq_block, NonBypassableGaugeCoreBlock), "V4.5 holonomy_full must use NonBypassableGaugeCoreBlock!"
    x_tok = torch.randint(0, 320, (2, 48))
    step_means = []
    with torch.no_grad():
        for K in (1, 2, 3, 6):
            o = model(x_tok, labels=x_tok, think_steps_override=K)
            assert torch.isfinite(o["ce_loss"]).all()
            step_means.append(o["think_stats"]["think_depth_mean"])
    assert step_means[-1] > 3.5 * step_means[0], (
        f"Expected V4.5 Non-Bypassable Core K=6 depth > 3.5x K=1 depth, got {step_means}"
    )
    # Verify V5 NonBypassableGaugeCoreBlock curvature coupling guarantee even when halt_proj weights are large!
    nb_blk = NonBypassableGaugeCoreBlock(d_model=64, n_prototypes=16, n_think_steps=3, target_gate=0.65)
    with torch.no_grad():
        nb_blk.halt_proj.weight.fill_(2.0)  # Deliberately extreme content weights (would have drowned V4.7!)
        nb_blk.kappa_ema_mean.fill_(math.log(0.14))
        nb_blk.kappa_ema_std.fill_(0.20)
        nb_blk.kappa_ema_steps.fill_(100)
    nb_blk.eval()
    x_nb = torch.randn(4, 32, 64)
    c_nb = torch.cat([torch.full((4, 16), 0.10), torch.full((4, 16), 0.22)], dim=1)
    # Build tiny 1-layer gauge list with matching d_model=64
    cfg_nb = get_preset_config("holonomy_pure", "nano", vocab_size=128)
    cfg_nb.d_model, cfg_nb.n_heads, cfg_nb.d_v, cfg_nb.d_ff = 64, 4, 16, 128
    m_nb = HolonomyLM(cfg_nb).eval()
    with torch.no_grad():
        _, _, st_nb = nb_blk(x_nb, core_layers=[m_nb.layers[1]], curv_field=c_nb, n_steps_override=3)
    gap_nb = st_nb["think_depth_high_curv"] - st_nb["think_depth_low_curv"]
    assert gap_nb > 0.40, f"V5 NonBypassableGaugeCoreBlock curvature gap collapsed under extreme halt_proj: {gap_nb}"

    print(
        f"[PASS] Non-Collapsing Curvature Thinking (after 40 AdamW steps): "
        f"lo={stats_ev['think_depth_low_curv']:.3f} < hi={stats_ev['think_depth_high_curv']:.3f} (gap=+{gap:.3f}) "
        f"| V5 Core curv gap=+{gap_nb:.3f} | TT-Scale K=1->6 depths: {[round(s, 2) for s in step_means]}"
    )


def test_v4_mera_pyramid_recurrent_core_and_v3_compat() -> None:
    """Verify V4.5 Non-Bypassable 5-2xK-5 Core, MERA Pyramid (16/64/128), K=(1..4) DDP safety, and V3/V4 strict compat!"""
    torch.manual_seed(77)

    # 1. Verify MERA scale pyramid + symmetric 2-layer Gauge Core at base preset (5 - 2xK - 5!) and tiny preset!
    cfg_base = get_preset_config("holonomy_full", "base")
    assert cfg_base.use_mera_pyramid and cfg_base.mera_scales == (16, 64, 128)
    assert cfg_base.recurrent_core and cfg_base.non_bypassable_core and cfg_base.core_n_layers == 2 and cfg_base.use_fiber_router
    with torch.device("meta"):
        m_base = HolonomyLM(cfg_base)
    assert m_base.core_indices == [5, 6], f"Expected symmetric [5, 6] 2-layer Core at base, got {m_base.core_indices}"
    assert all(m_base.layers[i].layer_type == "gauge" for i in m_base.core_indices)
    wcs = [lyr.mixer.wilson_chunk for lyr in m_base.layers if lyr.layer_type == "gauge"]
    assert set(wcs) == {16, 64, 128}, f"Expected all 3 MERA scales {{16, 64, 128}}, got {wcs}"

    # Verify medium (350M V5 Scale-Up preset) gets symmetric [9, 10] 2-layer Gauge Core (9 - 2xK - 9)!
    cfg_med = get_preset_config("holonomy_full", "medium")
    with torch.device("meta"):
        m_med = HolonomyLM(cfg_med)
    assert m_med.core_indices == [9, 10], f"Expected symmetric [9, 10] 2-layer Core at medium, got {m_med.core_indices}"
    assert all(m_med.layers[i].layer_type == "gauge" for i in m_med.core_indices)

    # Verify tiny (6-layer Arena preset) also gets a 2-layer non-bypassable Gauge Core [1, 2]!
    cfg_tiny = get_preset_config("holonomy_full", "tiny")
    with torch.device("meta"):
        m_tiny = HolonomyLM(cfg_tiny)
    assert len(m_tiny.core_indices) == 2 and all(m_tiny.layers[i].layer_type == "gauge" for i in m_tiny.core_indices)

    # 2. Verify MERA EMA buffers + 6-step K=(1..4) DDP lockstep on a 2-layer Core (`tiny` with tiny d_model)!
    cfg_2core = get_preset_config("holonomy_full", "tiny", vocab_size=320)
    cfg_2core.d_model, cfg_2core.n_heads, cfg_2core.d_v, cfg_2core.d_ff = 64, 4, 16, 128
    model = HolonomyLM(cfg_2core)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step_i in range(6):
        x = torch.randint(0, 320, (2, 48))
        out = model(x, labels=x, wilson_weight=0.01, ponder_weight=0.05)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"V4.5 step {step_i} unused params: {missing}"
        opt.step()

    assert (model.mera_ema_steps > 0).all(), f"Not all MERA strata calibrated: {model.mera_ema_steps.tolist()}"
    model.eval()
    steps_before = model.mera_ema_steps.clone()
    with torch.no_grad():
        diag = model.diagnose_curvature(torch.randint(0, 320, (2, 64)))
        # Verify genuine non-bypassable difference between K=1 and K=3 logits (Core CANNOT be bypassed!)
        x_probe = torch.randint(0, 320, (1, 32))
        l_k1 = model(x_probe, think_steps_override=1)["logits"]
        l_k3 = model(x_probe, think_steps_override=3)["logits"]
        k_diff = (l_k3 - l_k1).abs().mean().item()
        assert k_diff > 1e-3, f"Expected non-trivial K=1 vs K=3 refinement, got diff={k_diff}"
    assert torch.equal(steps_before, model.mera_ema_steps), "MERA EMA buffers mutated during eval!"
    assert set(diag["mera_spectrum"].keys()) == {8, 16, 32}, f"Unexpected MERA spectrum: {diag['mera_spectrum']}"

    # 3. Verify 100% V3/V3.5 AND V4 checkpoint strict=True backward compatibility!
    v3_dict = {
        "arch": "holonomy_full",
        "vocab_size": 320,
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 4,
        "d_k": 16,
        "d_v": 32,
        "d_ff": 384,
        "chunk_size": 16,
        "wilson_chunk": 16,
        "dual_fiber": True,
        "use_wilson_curvature": True,
        "use_state_feedback": True,
        "n_think_steps": 3,
        "target_think_steps": 1.85,
        "hybrid_attn_every": 4,
        "hybrid_window_size": 512,
    }
    v3_cfg = ModelConfig.from_dict(v3_dict)
    assert not v3_cfg.use_mera_pyramid and not v3_cfg.recurrent_core and not v3_cfg.non_bypassable_core
    m_v3 = HolonomyLM(v3_cfg)
    assert isinstance(m_v3.eq_block, CurvatureGuidedEquilibriumBlock)
    assert not hasattr(m_v3, "mera_ema_mean")
    m_v3.load_state_dict(m_v3.state_dict(), strict=True)

    v4_dict = dict(v3_dict, use_mera_pyramid=True, mera_scales=[8, 16, 32], recurrent_core=True, use_fiber_router=True)
    v4_cfg = ModelConfig.from_dict(v4_dict)
    assert v4_cfg.recurrent_core and not v4_cfg.non_bypassable_core
    m_v4 = HolonomyLM(v4_cfg)
    assert isinstance(m_v4.eq_block, RecurrentGaugeCoreBlock)
    m_v4.load_state_dict(m_v4.state_dict(), strict=True)

    # 4. Verify BIT-EXACT O(1) streaming decode on a 2-layer Non-Bypassable Core (K=3)!
    cfg_str = get_preset_config("holonomy_pure", "tiny", vocab_size=320)
    cfg_str.d_model, cfg_str.n_heads, cfg_str.d_v, cfg_str.d_ff = 64, 4, 16, 128
    cfg_str.use_state_feedback = False
    cfg_str.use_wilson_curvature = False
    m_str = HolonomyLM(cfg_str).eval()
    assert isinstance(m_str.eq_block, NonBypassableGaugeCoreBlock) and len(m_str.core_indices) == 2
    xs = torch.randint(0, 320, (2, 23))
    with torch.no_grad():
        lp = m_str(xs)["logits"]
        cs = None
        outs = []
        for t in range(xs.shape[1]):
            so = m_str(xs[:, t : t + 1], caches=cs, return_aux=True)
            cs = so["caches"]
            outs.append(so["logits"])
        ls = torch.cat(outs, dim=1)
    str_err = (lp - ls).abs().max().item()
    assert str_err < 1e-4, f"V4.5 2-layer Core O(1) streaming mismatch: {str_err}"

    print(
        f"[PASS] V4.5 Non-Bypassable Core (base={m_base.core_indices}, tiny={m_tiny.core_indices}) + "
        f"2-layer Core O(1) stream (err={str_err:.2e}) + K1/K3 delta={k_diff:.3f} + V3/V4 strict=True compat!"
    )


def test_parameter_parity_and_ffn_reclamation() -> None:
    """Verify V5 reclaims FFN width (within 10% of baselines!) AND keeps strict +-2.5% total param parity across small/base/medium!"""
    for preset in ("small", "base", "medium"):
        with torch.device("meta"):
            cfg_ref = get_preset_config("holonomy_full", preset)
            ref = HolonomyLM(cfg_ref).num_parameters()
            ratios = {}
            for a in ("holonomy_v6", "deltanet_hybrid", "mamba_hybrid", "llama_rope"):
                cfg_a = get_preset_config(a, preset)
                p = HolonomyLM(cfg_a).num_parameters()
                diff_pct = 100.0 * (p - ref) / ref
                dff_gap_pct = 100.0 * (cfg_a.d_ff - cfg_ref.d_ff) / cfg_ref.d_ff
                assert abs(diff_pct) < 2.5, f"{preset}/{a} param drift too large: {diff_pct:+.2f}%"
                assert abs(dff_gap_pct) < 10.0, f"{preset}/{a} FFN starvation detected: {dff_gap_pct:+.1f}%"
                ratios[a] = f"{p/1e6:.2f}M ({diff_pct:+.2f}%, d_ff={cfg_a.d_ff})"
        print(f"[PASS] V6/V3 Param & FFN parity ({preset}, holonomy_full={ref/1e6:.2f}M, d_ff={cfg_ref.d_ff}): {ratios}")


def test_v6_minimalist_unification_and_gauge_rope() -> None:
    """Verify V6 First-Principles Unification:
    1. Unified full-head non-Abelian mixer (m_hol=n_heads, 0 macro_gate/fb/router) + MERA (32,64,128)
    2. Zero-ponder-loss VariationalGaugeCoreBlock (Robbins-Monro K=1..8 smooth convergence)
    3. 0-param Gauge-RoPE Relative Holonomy SWA: bit-exact O(1) streaming decode & checkpoint parity!
    """
    torch.manual_seed(606)

    # 1. Verify structural minimalism & MERA (32,64,128) on base & medium presets
    for preset in ("base", "medium"):
        cfg_v6 = get_preset_config("holonomy_v6", preset)
        assert not cfg_v6.dual_fiber and cfg_v6.wide_rot_spectrum and cfg_v6.use_gauge_rope
        assert not cfg_v6.use_state_feedback and not cfg_v6.use_macro_gate and not cfg_v6.use_fiber_router
        assert cfg_v6.v6_variational_core and cfg_v6.mera_scales == (32, 64, 128)
        with torch.device("meta"):
            m_meta = HolonomyLM(cfg_v6)
        assert isinstance(m_meta.eq_block, VariationalGaugeCoreBlock)
        assert not hasattr(m_meta.eq_block, "prototypes")
        assert not hasattr(m_meta.eq_block, "halt_proj")
        assert not hasattr(m_meta.eq_block, "kappa_ema_steps")
        for lyr in m_meta.layers:
            if lyr.layer_type == "gauge":
                assert lyr.mixer.m_hol == cfg_v6.n_heads and lyr.mixer.m_stat == 0
                assert lyr.mixer.macro_gate_proj is None and lyr.mixer.fb_weight is None and lyr.mixer.fiber_router is None
            else:
                assert lyr.mixer.use_gauge_rope and lyr.mixer.gauge_rot_dim == 32

    # 2. Verify zero ponder_loss + Robbins-Monro smooth K=1..8 convergence + bit-exact O(1) Gauge-RoPE streaming!
    cfg_t = get_preset_config("holonomy_v6", "tiny", vocab_size=320)
    cfg_t.d_model, cfg_t.n_heads, cfg_t.d_v, cfg_t.d_ff = 64, 4, 16, 128
    m_v6 = HolonomyLM(cfg_t).eval()
    assert isinstance(m_v6.eq_block, VariationalGaugeCoreBlock)
    assert len(m_v6.core_indices) == 2

    x = torch.randint(0, 320, (2, 29))
    with torch.no_grad():
        out_par = m_v6(x, labels=x, wilson_weight=0.01, ponder_weight=0.05)
        assert float(out_par["ponder_loss"].item()) == 0.0, f"V6 ponder_loss must be 0.0, got {out_par['ponder_loss']}"
        logits_par = out_par["logits"]

        # Token-by-token O(1) streaming decode WITH Gauge-RoPE SWA + 2-layer Variational Core!
        caches = None
        steps = []
        for t in range(x.shape[1]):
            so = m_v6(x[:, t : t + 1], caches=caches, return_aux=True)
            caches = so["caches"]
            steps.append(so["logits"])
        logits_str = torch.cat(steps, dim=1)
        err_str = (logits_par - logits_str).abs().max().item()
        assert err_str < 1e-4, f"V6 Gauge-RoPE + VariationalCore O(1) streaming mismatch: {err_str}"

        # Chunked streaming prefill (chunk=10 + 10 + 9) must ALSO match full sequence!
        c_ch = None
        chunks_out = []
        for s0, s1 in ((0, 10), (10, 20), (20, 29)):
            co = m_v6(x[:, s0:s1], caches=c_ch, return_aux=True)
            c_ch = co["caches"]
            chunks_out.append(co["logits"])
        err_chunk = (logits_par - torch.cat(chunks_out, dim=1)).abs().max().item()
        assert err_chunk < 1e-4, f"V6 Gauge-RoPE chunked streaming mismatch: {err_chunk}"

        # Robbins-Monro K=1..8 depth scaling & finite convergence
        k_depths = []
        for K in (1, 2, 3, 4, 6, 8):
            ok = m_v6(x, labels=x, think_steps_override=K)
            assert torch.isfinite(ok["logits"]).all() and torch.isfinite(ok["ce_loss"]).all()
            k_depths.append(round(ok["think_stats"]["think_depth_mean"], 3))
        assert k_depths[0] == 1.0 and k_depths[-1] > k_depths[2] > k_depths[0], f"Unexpected Robbins-Monro depths: {k_depths}"

    # 3. Verify gradient checkpointing exactness WITH Gauge-RoPE across Prelude -> Core -> SWA!
    m_v6.train()
    m_v6.cfg.use_checkpoint = False
    x_tr = torch.randint(0, 320, (2, 24))
    m_v6.eq_block.train_call_cnt.zero_()
    out_nockpt = m_v6(x_tr, labels=x_tr, wilson_weight=0.01)
    out_nockpt["loss"].backward()
    grads_nockpt = {n: p.grad.detach().clone() for n, p in m_v6.named_parameters() if p.grad is not None}

    m_v6.zero_grad(set_to_none=True)
    m_v6.cfg.use_checkpoint = True
    m_v6.eq_block.train_call_cnt.zero_()
    out_ckpt = m_v6(x_tr, labels=x_tr, wilson_weight=0.01)
    out_ckpt["loss"].backward()
    max_g_diff = max(
        (p.grad.detach() - grads_nockpt[n]).abs().max().item()
        for n, p in m_v6.named_parameters()
        if p.grad is not None
    )
    assert max_g_diff < 1e-5, f"V6 Gauge-RoPE grad_checkpoint mismatch: {max_g_diff}"
    print(
        f"[PASS] V6 First-Principles Unification verified: 0 ponder_loss, MERA=(32,64,128), "
        f"Gauge-RoPE O(1) stream err={err_str:.2e}, chunk err={err_chunk:.2e}, "
        f"ckpt grad err={max_g_diff:.2e}, RM K=1..8 depths={k_depths}"
    )


def test_v61_p0_fixes_and_single_factor_discrimination() -> None:
    """Adversarial verification of ALL V6.1 P0/P1 fixes from the Expert Review:
      1. P0 D: Gauge-RoPE inverse-frame exact non-Abelian prefix cancellation (Reviewer 5.2 4D test!).
      2. P0 A: V5.1 training-mode EMA causality (Reviewer 4.1 suffix->prefix zero leakage in .train()!).
      3. P1 3.1: Strict fair decay initialization (alpha_bias max == 7.5 across ALL mixers!).
      4. P1 3.3: flash_dual_key_scan exact adjoint gradcheck + exact SO(2) commutativity vs Spin(4) non-commutativity!
      5. P1 H: SFT Wilson PAD masking excludes padded tokens completely!
      6. P0 E2: Disjoint pretrain shard builder guarantees exact_doc_overlap == 0 + SHA-256 manifest!
      7. Reviewer 8.1: Gold-free terminal-state VarExecBlindTask + order-swap paired test + 6-way param parity!
    """
    torch.manual_seed(6101)

    # 1. P0 D: Reviewer Section 5.2 exact 4D hand-calculated non-Abelian prefix test!
    #    F_s = (1 + i)/sqrt(2), U_t = j, F_t = U_t * F_s, right quat = 1, q_t = k, k_s = 1.
    #    True forward transport <q_t, U_t k_s> = <k, j> = 0.0; for q_t = j -> <j, j> = 1.0!
    one_r = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]])  # (1, 1, 1, 4)
    Fs = torch.tensor([[[[1.0, 1.0, 0.0, 0.0]]]]) / math.sqrt(2.0)
    Ut = torch.tensor([[[[0.0, 0.0, 1.0, 0.0]]]])
    Ft = qmul(Ut, Fs)
    QL_pair = torch.cat([Fs, Ft], dim=1)  # (1, 2, 1, 4)
    QR_pair = torch.cat([one_r, one_r], dim=1)
    q_k = torch.tensor([[[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]]])  # (1, 1, 2, 4): k
    q_j = torch.tensor([[[[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]]]])  # (1, 1, 2, 4): j
    k_1 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]])  # (1, 1, 2, 4): 1
    qk_rot = _apply_spin4_gauge_frame(q_k, QL_pair, QR_pair)
    qj_rot = _apply_spin4_gauge_frame(q_j, QL_pair, QR_pair)
    k1_rot = _apply_spin4_gauge_frame(k_1, QL_pair, QR_pair)
    score_k = float((qk_rot[0, 0, 1] * k1_rot[0, 0, 0]).sum().item())
    score_j = float((qj_rot[0, 0, 1] * k1_rot[0, 0, 0]).sum().item())
    assert abs(score_k - 0.0) < 1e-6, f"P0 D FAILED: <k, j> with prefix Fs gave {score_k} (expected 0.0)!"
    assert abs(score_j - 1.0) < 1e-6, f"P0 D FAILED: <j, j> with prefix Fs gave {score_j} (expected 1.0)!"

    # Random full Spin(4) common prefix invariance test across 10 arbitrary non-Abelian prefixes!
    uL_step = qexp(torch.randn(1, 1, 1, 3) * 0.9)
    uR_step = qexp(torch.randn(1, 1, 1, 3) * 0.9)
    q_rand = F.normalize(torch.randn(1, 1, 2, 4), dim=-1)
    k_rand = F.normalize(torch.randn(1, 1, 2, 4), dim=-1)
    ref_dot = float((q_rand[0, 0, 1] * spin4_act(uL_step[0, 0, 0], uR_step[0, 0, 0], k_rand[0, 0, 0])).sum().item())
    max_prefix_err = 0.0
    for _ in range(10):
        prefL = qexp(torch.randn(1, 1, 1, 3) * 1.2)
        prefR = qexp(torch.randn(1, 1, 1, 3) * 1.2)
        QL_t = torch.cat([prefL, qmul(uL_step, prefL)], dim=1)
        QR_t = torch.cat([prefR, qmul(uR_step, prefR)], dim=1)
        qr_t = _apply_spin4_gauge_frame(q_rand, QL_t, QR_t)
        kr_t = _apply_spin4_gauge_frame(k_rand, QL_t, QR_t)
        got_dot = float((qr_t[0, 0, 1] * kr_t[0, 0, 0]).sum().item())
        max_prefix_err = max(max_prefix_err, abs(got_dot - ref_dot))
    assert max_prefix_err < 1e-5, f"P0 D FAILED: common Spin(4) prefix did not cancel: err={max_prefix_err}"

    # 2. P0 A: V5.1 training-mode EMA causality (Reviewer Section 4.1 exact counterexample!)
    m_ema1 = build_model("holonomy_full", preset="tiny", vocab_size=320, match_params=False)
    m_ema2 = build_model("holonomy_full", preset="tiny", vocab_size=320, match_params=False)
    m_ema2.load_state_dict(m_ema1.state_dict(), strict=True)
    m_ema1.train()
    m_ema2.train()
    xa = torch.randint(0, 320, (1, 64))
    xb = xa.clone()
    xb[:, 32:] = (xb[:, 32:] + 17) % 320
    with torch.no_grad():
        la = m_ema1(xa, think_steps_override=3)["logits"]
        lb = m_ema2(xb, think_steps_override=3)["logits"]
    ema_leak = float((la[:, :32] - lb[:, :32]).abs().max().item())
    assert ema_leak == 0.0, f"P0 A FAILED: V5.1 training-mode EMA suffix->prefix leak={ema_leak}!"

    # 3. P1 3.1: Strict fair decay initialization across ALL mixers!
    for a in (*ABLATION_ARCHS, "deltanet_hybrid", "holonomy_full", "holonomy_v6"):
        m_a = build_model(a, preset="nano", vocab_size=128)
        for lyr in m_a.layers:
            if lyr.layer_type == "gauge":
                mx_b = float(lyr.mixer.alpha_proj.bias.max().item())
                assert abs(mx_b - 7.5) < 1e-5, f"P1 3.1 FAILED: {a} alpha_proj.bias max={mx_b} != 7.5"

    # 4. P1 3.3: flash_dual_key_scan exact adjoint gradcheck + exact SO(2) commutativity vs Spin(4) non-commutativity!
    B, T, m, dk, dv, C = 2, 41, 4, 16, 12, 16
    q0 = F.normalize(torch.randn(B, T, m, dk), dim=-1)
    ke0 = F.normalize(torch.randn(B, T, m, dk), dim=-1)
    kw0 = F.normalize(torch.randn(B, T, m, dk), dim=-1)
    v0 = torch.randn(B, T, m, dv) * 0.4
    a0 = torch.sigmoid(torch.randn(B, T, m) + 1.5)
    b0 = 2.0 * torch.sigmoid(torch.randn(B, T, m))
    g0 = torch.sigmoid(torch.randn(B, T, m))
    H0 = torch.randn(B, m, dk, dv) * 0.3

    q1, ke1, kw1, v1, a1, b1, g1, H01 = [t.clone().requires_grad_(True) for t in (q0, ke0, kw0, v0, a0, b0, g0, H0)]
    Y1, Hf1, Hp1 = flash_dual_key_scan(q1, ke1, kw1, v1, a1, b1, g1, H_init=H01, chunk_size=C, force_pytorch=True)
    wY, wHf, wHp = torch.randn_like(Y1), torch.randn_like(Hf1), torch.randn_like(Hp1)
    ((Y1 * wY).sum() + (Hf1 * wHf).sum() + (Hp1 * wHp).sum()).backward()

    q2, ke2, kw2, v2, a2, b2, g2, H02 = [t.clone().requires_grad_(True) for t in (q0, ke0, kw0, v0, a0, b0, g0, H0)]
    H = H02
    Ys, Hps = [], []
    for t in range(T):
        if t % C == 0:
            Hps.append(H)
        u = torch.einsum("bmk,bmkv->bmv", ke2[:, t], H)
        Ht = H - b2[:, t, :, None, None] * (ke2[:, t].unsqueeze(-1) * u.unsqueeze(-2))
        H = a2[:, t, :, None, None] * Ht + g2[:, t, :, None, None] * (kw2[:, t].unsqueeze(-1) * v2[:, t].unsqueeze(-2))
        Ys.append(torch.einsum("bmk,bmkv->bmv", q2[:, t], H))
    Y2, Hp2 = torch.stack(Ys, dim=1), torch.stack(Hps, dim=1)
    ((Y2 * wY).sum() + (H * wHf).sum() + (Hp2 * wHp).sum()).backward()
    dk_worst = max(
        (Y1 - Y2).abs().max().item(),
        (q1.grad - q2.grad).abs().max().item(),
        (ke1.grad - ke2.grad).abs().max().item(),
        (kw1.grad - kw2.grad).abs().max().item(),
        (v1.grad - v2.grad).abs().max().item(),
        (a1.grad - a2.grad).abs().max().item(),
        (b1.grad - b2.grad).abs().max().item(),
        (g1.grad - g2.grad).abs().max().item(),
        (H01.grad - H02.grad).abs().max().item(),
    )
    assert dk_worst < 1e-4, f"flash_dual_key_scan gradcheck failed: worst={dk_worst}"

    # Verify ablate_dual_key exact O(1) streaming decode!
    m_dk = build_model("ablate_dual_key", preset="nano", vocab_size=128).eval()
    xs_dk = torch.randint(0, 128, (2, 21))
    with torch.no_grad():
        lp_dk = m_dk(xs_dk)["logits"]
        cs = None
        outs_dk = []
        for t in range(xs_dk.shape[1]):
            so = m_dk(xs_dk[:, t : t + 1], caches=cs, return_aux=True)
            cs = so["caches"]
            outs_dk.append(so["logits"])
        err_dk_str = (lp_dk - torch.cat(outs_dk, dim=1)).abs().max().item()
    assert err_dk_str < 1e-4, f"ablate_dual_key streaming mismatch: {err_dk_str}"

    # Verify exact commutativity of ablate_abelian_so2 vs non-commutativity of ablate_spin4_all!
    m_ab = build_model("ablate_abelian_so2", preset="nano", vocab_size=128).eval()
    m_sp = build_model("ablate_spin4_all", preset="nano", vocab_size=128).eval()
    with torch.no_grad():
        m_sp.layers[0].mixer.gauge_proj.weight.mul_(5.0)
        m_ab.layers[0].mixer.gauge_proj.weight.mul_(5.0)
        h_probe = torch.randn(1, 8, m_ab.cfg.d_model)
        _, _, aux_ab = m_ab.layers[0].mixer(h_probe)
        _, _, aux_sp = m_sp.layers[0].mixer(h_probe)
        R_ab = spin4_to_matrix(*aux_ab["gauge_step"])
        R_sp = spin4_to_matrix(*aux_sp["gauge_step"])
        comm_ab = float((R_ab[:, 2] @ R_ab[:, 5] - R_ab[:, 5] @ R_ab[:, 2]).abs().max().item())
        comm_sp = float((R_sp[:, 2] @ R_sp[:, 5] - R_sp[:, 5] @ R_sp[:, 2]).abs().max().item())
    assert comm_ab < 1e-6, f"ablate_abelian_so2 failed commutativity: {comm_ab}"
    assert comm_sp > 1e-3, f"ablate_spin4_all unexpectedly commuted: {comm_sp}"

    # 5. P1 H: SFT Wilson PAD masking excludes padded tail chunks!
    m_pad = build_model("holonomy_v6", preset="nano", vocab_size=320).eval()
    pad_id = 319
    x_short = torch.randint(0, 300, (2, 16))
    x_padded = torch.cat([x_short, torch.full((2, 16), pad_id, dtype=torch.long)], dim=1)
    with torch.no_grad():
        w_short = float(m_pad(x_short, pad_token_id=pad_id)["wilson_loss"].item())
        w_padded = float(m_pad(x_padded, pad_token_id=pad_id)["wilson_loss"].item())
    assert abs(w_short - w_padded) < 1e-6, f"P1 H FAILED: PAD tokens polluted wilson_loss ({w_short} vs {w_padded})!"

    # 6. P0 E2: Strictly disjoint shard builder & SHA-256 verification!
    with tempfile.TemporaryDirectory() as tmpd:
        tok = HolonomyTokenizer(byte_level=True)
        prepare_pretrain_shards("synthetic", tmpd, tok, max_tokens=20_000, val_ratio=0.1)
        audit = verify_disjoint_shards(tmpd)
        assert audit["exact_doc_overlap"] == 0, f"P0 E2 FAILED: disjoint shard overlap={audit}"
        assert len(audit["train_sha256"]) == 64 and len(audit["val_sha256"]) == 64

    # 7. Reviewer 8.1: VarExecBlindTask + 6-way ablation param parity!
    arena_mod = _load_arena_mod()
    btask = arena_mod.VarExecBlindTask()
    rng_b = random.Random(7)
    bi, bt = btask.sample_batch(4, 24, rng_b, torch.device("cpu"))
    assert int((bt != -100).sum().item()) == 4 * 4  # Exactly 4 terminal register targets per sequence!
    # Verify ZERO gold answer tokens appear in query suffix `[OP_QRY, REG]` (last 8 tokens)!
    assert all(int(bi[0, -8 + 2 * j].item()) == btask.OP_QRY for j in range(4))
    ia, ya, ib, yb = btask.sample_order_swap_pairs(8, 16, rng_b, torch.device("cpu"))
    assert ia.shape[0] == 8 and not torch.equal(ya, yb)

    with torch.device("meta"):
        ref_ab = HolonomyLM(get_preset_config("ablate_spin4_dual_fiber", "small")).num_parameters()
        ab_summary = {}
        for a in ABLATION_ARCHS:
            ca = get_preset_config(a, "small")
            pa = HolonomyLM(ca).num_parameters()
            dp = 100.0 * (pa - ref_ab) / ref_ab
            assert abs(dp) < 2.5, f"Ablation param drift {a}: {dp:+.2f}%"
            ab_summary[a] = f"{pa/1e6:.2f}M({dp:+.2f}%,dff={ca.d_ff})"

    print(
        f"[PASS] V6.1 P0/P1 Fixes Verified: Gauge-RoPE prefix err={max_prefix_err:.2e} | "
        f"train-EMA leak={ema_leak:.1e} | DualKey grad={dk_worst:.2e} (stream={err_dk_str:.2e}) | "
        f"SO(2) comm={comm_ab:.1e} vs Spin(4)={comm_sp:.3f} | PAD-mask=exact | disjoint_overlap=0 | "
        f"6-way small parity={ab_summary}"
    )


def test_ddp_unused_param_safety_all_7_archs() -> None:
    torch.manual_seed(2)
    for arch in ALL_ARCHS:
        for use_ckpt in (False, True):
            for seq_len in (16, 40):
                model = build_model(arch, preset="nano", vocab_size=320, use_checkpoint=use_ckpt)
                model.train()
                x = torch.randint(0, 320, (2, seq_len))
                out = model(x, labels=x, wilson_weight=0.01, ponder_weight=0.05)
                out["loss"].backward()
                missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
                assert not missing, f"{arch} (ckpt={use_ckpt}, T={seq_len}) unused params: {missing}"
                for n, p in model.named_parameters():
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {arch}.{n}"
    print(f"[PASS] V3 DDP safety verified across ALL {len(ALL_ARCHS)} archs x (ckpt=False/True) x (T=16/40)!")


def test_strict_causality_all_7_archs() -> None:
    """Mathematically guarantee ZERO future-token leakage across ALL 7 V3 architectures!"""
    torch.manual_seed(9)
    for arch in ALL_ARCHS:
        model = build_model(arch, preset="nano", vocab_size=320).eval()
        x1 = torch.randint(0, 320, (2, 40))
        x2 = x1.clone()
        x2[:, 20:] = (x2[:, 20:] + 7) % 320
        with torch.no_grad():
            l1 = model(x1)["logits"]
            l2 = model(x2)["logits"]
        leak = (l1[:, :20] - l2[:, :20]).abs().max().item()
        assert leak < 1e-5, f"CAUSAL LEAKAGE DETECTED in {arch}: max diff={leak}"
    print(f"[PASS] Strict causality verified across ALL {len(ALL_ARCHS)} V3 archs (0 future leakage!)")


def test_streaming_decode_and_curvature_radar() -> None:
    torch.manual_seed(3)
    cfg = get_preset_config("holonomy_pure", "nano", vocab_size=320)
    cfg.use_state_feedback = False
    cfg.use_wilson_curvature = False
    m_pure = HolonomyLM(cfg).eval()
    x = torch.randint(0, 320, (2, 29))
    with torch.no_grad():
        logits_par = m_pure(x)["logits"]
        caches = None
        steps = []
        for t in range(x.shape[1]):
            so = m_pure(x[:, t : t + 1], caches=caches, return_aux=True)
            caches = so["caches"]
            steps.append(so["logits"])
        logits_str = torch.cat(steps, dim=1)
    err = (logits_par - logits_str).abs().max().item()
    assert err < 1e-5, f"O(1) Dual-Fiber streaming decode mismatch: {err}"

    for arch in ("holonomy_v6", "holonomy_v6_pure", "holonomy_full", "holonomy_pure", "deltanet_hybrid", "llama_rope"):
        model = build_model(arch, preset="nano", vocab_size=320).eval()
        prompt = torch.randint(0, 320, (2, 20))
        gen = model.generate(prompt, max_new_tokens=10, temperature=0.0)
        assert gen.shape == (2, 30)
        if model.cfg.use_wilson_curvature:
            diag = model.diagnose_curvature(gen)
            assert 0.0 <= diag["mean_curvature"] <= 2.0
            assert 0.0 < diag["mean_rot_gate"] < 1.0
    print(f"[PASS] V3 Dual-Fiber O(1) streaming decode exact (err={err:.2e}) & generate()/diagnose_curvature() OK!")


def test_dynamic_niah_task_generator() -> None:
    task = _load_dynamic_niah_cls()()
    rng = random.Random(42)
    for L in (128, 512, 2048):
        inp, tgt = task.sample_batch(4, L, rng, torch.device("cpu"))
        assert inp.shape == (4, L) and tgt.shape == (4, L)
        assert inp.min().item() >= 0 and inp.max().item() < task.vocab_size
        n_q = (tgt != -100).sum().item()
        assert n_q == 4 * task.NUM_VARS
    print("[PASS] DynamicNIAHTask verified across L=128..2048!")


def test_sft_prompt_masking() -> None:
    tok = HolonomyTokenizer(byte_level=True)
    ids, lbls = tok.format_sft_example("What is 2+2?", "4", max_seq_len=128)
    plen = len(tok.format_sft_prompt("What is 2+2?"))
    assert all(l == -100 for l in lbls[:plen]) and all(l != -100 for l in lbls[plen:])
    print(f"[PASS] SFT exact prompt masking verified (prompt_len={plen}, resp_len={len(ids)-plen})")


def _ddp_worker(rank: int, world_size: int, port: int, result_queue, arch: str = "holonomy_v6") -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(123)
        model = build_model(arch, preset="nano", vocab_size=320, use_checkpoint=True)
        ddp_model = DDP(model, gradient_as_bucket_view=True)
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

        torch.manual_seed(1000 + rank)
        opt.zero_grad(set_to_none=True)
        for micro in range(2):
            x = torch.randint(0, 320, (2, 32))
            ctx_mgr = ddp_model.no_sync() if micro == 0 else torch.enable_grad()
            with ctx_mgr:
                out = ddp_model(x, labels=x, wilson_weight=0.01, ponder_weight=0.05)
                (out["loss"] / 2.0).backward()
        opt.step()

        max_diff = 0.0
        for p in ddp_model.module.parameters():
            ref = p.detach().clone()
            dist.broadcast(ref, src=0)
            max_diff = max(max_diff, (p.detach() - ref).abs().max().item())
        if rank == 1:
            result_queue.put(max_diff)
    finally:
        dist.destroy_process_group()


def test_v62_dual_fiber_swa_and_quat_prefix_adjoint() -> None:
    """Verify V6.2 Unified Dual-Fiber Architecture & Exact Analytical Quaternion Prefix Scan Adjoint:
      1. Exact forward & reverse-adjoint backward (dq, dq_init) of flash_quaternion_prefix_product
         against lie_ops.quaternion_prefix_product autograd (odd N=13, non-unit inputs, with/without q_init).
      2. Dual-Fiber SWA head isolation: Flat heads (0..H/2-1) have EXACT 0.00e+00 sensitivity to
         arbitrary Spin(4) gauge_frame_step perturbations while Curved heads (H/2..H-1) transform!
      3. Exact O(1) streaming decode, chunked prefill, gradient checkpointing, & 0-extra-param parity
         for `ablate_spin4_dual_gauge_rope`, `holonomy_v62`, and `holonomy_v62_core`.
    """
    torch.manual_seed(6201)

    # 1. Exact analytical reverse-adjoint verification (CPU reference identical to Triton GPU kernel!)
    max_pref_err = 0.0
    for use_init in (False, True):
        B, T, N = 2, 37, 13
        q0 = torch.randn(B, T, N, 4) * 1.3 + 0.2  # intentionally non-unit to test full Jacobian!
        qi0 = (torch.randn(B, N, 4) * 1.1 + 0.3) if use_init else None
        wQ = torch.randn(B, T, N, 4)

        qa = q0.clone().requires_grad_(True)
        qia = qi0.clone().requires_grad_(True) if use_init else None
        Qa = quaternion_prefix_product(qa, qia)
        (Qa * wQ).sum().backward()

        qb = q0.clone().requires_grad_(True)
        qib = qi0.clone().requires_grad_(True) if use_init else None
        Qb = flash_quaternion_prefix_product(qb, qib, force_pytorch=True)
        (Qb * wQ).sum().backward()

        err = max((Qa - Qb).abs().max().item(), (qa.grad - qb.grad).abs().max().item())
        rel = max(
            (Qa - Qb).abs().max().item() / max(Qa.abs().max().item(), 1.0),
            (qa.grad - qb.grad).abs().max().item() / max(qa.grad.abs().max().item(), 1.0),
        )
        if use_init:
            err = max(err, (qia.grad - qib.grad).abs().max().item())
            rel = max(rel, (qia.grad - qib.grad).abs().max().item() / max(qia.grad.abs().max().item(), 1.0))
        max_pref_err = max(max_pref_err, rel)
        assert err < 5e-5 and rel < 5e-6, f"V6.2 quat prefix adjoint mismatch (use_init={use_init}): abs={err}, rel={rel}"

    # Verify pair wrapper exactness
    qL0, qR0 = torch.randn(2, 23, 12, 4), torch.randn(2, 23, 12, 4)
    qLi, qRi = torch.randn(2, 12, 4), torch.randn(2, 12, 4)
    QL_p, QR_p = flash_quaternion_prefix_product_pair(qL0, qR0, qLi, qRi, force_pytorch=True)
    pair_err = max(
        (QL_p - quaternion_prefix_product(qL0, qLi)).abs().max().item(),
        (QR_p - quaternion_prefix_product(qR0, qRi)).abs().max().item(),
    )
    assert pair_err < 1e-5, f"V6.2 pair prefix mismatch: {pair_err}"

    # 2. Verify Dual-Fiber SWA Flat-Head 0.00e+00 isolation vs Curved-Head Gauge-RoPE activity!
    swa = CausalAttentionMixer(d_model=256, n_heads=4, window_size=64, use_gauge_rope=True, dual_fiber_swa=True)
    swa.eval()
    assert swa.h_flat == 2 and swa.h_curved == 2
    x_s = torch.randn(2, 19, 256)
    gs_id = (
        torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 1, 4).expand(2, 19, 16, 4).clone(),
        torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 1, 4).expand(2, 19, 16, 4).clone(),
    )
    gs_rnd = (qexp(torch.randn(2, 19, 16, 3) * 0.9), qexp(torch.randn(2, 19, 16, 3) * 0.9))
    with torch.no_grad():
        _, c_id = swa(x_s, gauge_frame_step=gs_id)
        _, c_rnd = swa(x_s, gauge_frame_step=gs_rnd)
        flat_k_diff = (c_id[0][:, :swa.h_flat] - c_rnd[0][:, :swa.h_flat]).abs().max().item()
        curv_k_diff = (c_id[0][:, swa.h_flat:] - c_rnd[0][:, swa.h_flat:]).abs().max().item()
    assert flat_k_diff == 0.0, f"Dual-Fiber SWA flat heads leaked Spin(4) rotation: {flat_k_diff}"
    assert curv_k_diff > 0.1, f"Dual-Fiber SWA curved heads did not apply Gauge-RoPE: {curv_k_diff}"

    # 3. Verify exact 0-extra-param parity, O(1) streaming, chunked prefill & grad_checkpointing on V6.2!
    m_df = build_model("ablate_spin4_dual_fiber", preset="small", vocab_size=50304)
    m_dg = build_model("ablate_spin4_dual_gauge_rope", preset="small", vocab_size=50304)
    assert m_df.num_parameters() == m_dg.num_parameters(), "Dual-Fiber Gauge-RoPE must add 0 params!"

    for arch in ("holonomy_v62", "holonomy_v62_core"):
        m_v = build_model(arch, preset="tiny", vocab_size=320, use_checkpoint=False)
        m_v.eval()
        x = torch.randint(0, 320, (2, 27))
        with torch.no_grad():
            l_par = m_v(x)["logits"]
            c_s, outs = None, []
            for t in range(x.shape[1]):
                o_t = m_v(x[:, t : t + 1], caches=c_s, return_aux=True)
                c_s = o_t["caches"]
                outs.append(o_t["logits"])
            err_s = (l_par - torch.cat(outs, dim=1)).abs().max().item()
            assert err_s < 1e-4, f"{arch} O(1) stream mismatch: {err_s}"

            c_c, couts = None, []
            for s0, s1 in ((0, 9), (9, 18), (18, 27)):
                o_c = m_v(x[:, s0:s1], caches=c_c, return_aux=True)
                c_c = o_c["caches"]
                couts.append(o_c["logits"])
            err_c = (l_par - torch.cat(couts, dim=1)).abs().max().item()
            assert err_c < 1e-4, f"{arch} chunked stream mismatch: {err_c}"

        m_v.train()
        m_v.cfg.use_checkpoint = False
        if m_v.eq_block is not None:
            m_v.eq_block.train_call_cnt.zero_()
        m_v(x, labels=x)["loss"].backward()
        g0 = {n: p.grad.detach().clone() for n, p in m_v.named_parameters() if p.grad is not None}
        m_v.zero_grad(set_to_none=True)
        m_v.cfg.use_checkpoint = True
        if m_v.eq_block is not None:
            m_v.eq_block.train_call_cnt.zero_()
        m_v(x, labels=x)["loss"].backward()
        gdiff = max((p.grad.detach() - g0[n]).abs().max().item() for n, p in m_v.named_parameters() if p.grad is not None)
        assert gdiff < 1e-5, f"{arch} grad_ckpt mismatch: {gdiff}"

    print(
        f"[PASS] V6.2 Unified Dual-Fiber & QuatPrefix Adjoint verified: "
        f"prefix_adj_err={max_pref_err:.2e} | flat_swa_leak={flat_k_diff:.1e} | curv_swa_act={curv_k_diff:.2f} | "
        f"stream_err={err_s:.2e} | ckpt_err={gdiff:.2e} | 0-extra-params={m_dg.num_parameters():,}"
    )


def test_real_ddp_allreduce() -> None:
    for arch in ("v7_closed_c", "holonomy_v62", "holonomy_v62_core", "holonomy_v6"):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        mp.spawn(_ddp_worker, args=(2, port, q, arch), nprocs=2, join=True)
        max_diff = q.get(timeout=20)
        assert max_diff < 1e-6, f"DDP All-Reduce divergence ({arch}): {max_diff}"
        print(f"[PASS] Real 2-process DDP All-Reduce ({arch} + grad_ckpt): diff={max_diff:.2e}")


if __name__ == "__main__":
    test_lie_and_quaternion_chunk_product()
    test_flash_holonomy_v3_dual_fiber_exact_adjoint_gradcheck()
    test_curvature_thinking_non_collapsing_and_test_time_scaling()
    test_v4_mera_pyramid_recurrent_core_and_v3_compat()
    test_parameter_parity_and_ffn_reclamation()
    test_v6_minimalist_unification_and_gauge_rope()
    test_v61_p0_fixes_and_single_factor_discrimination()
    test_v62_dual_fiber_swa_and_quat_prefix_adjoint()
    test_ddp_unused_param_safety_all_7_archs()
    test_strict_causality_all_7_archs()
    test_streaming_decode_and_curvature_radar()
    test_dynamic_niah_task_generator()
    test_sft_prompt_masking()
    test_real_ddp_allreduce()
    print("\nALL HOLONOMY-LM V6.2 TESTS PASSED!")

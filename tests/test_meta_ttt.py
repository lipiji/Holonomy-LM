"""Comprehensive Verification Suite for Holonomy-LM V5.1 Pillar B: Bi-Level Meta-Curvature-TTT.

Verifies:
  1. Exact bi-level episode differentiability via `torch.func.functional_call`:
     - BOTH pure zero-drift Meta-Plasticity (`base_lr == 0`, model frozen -> 0.00 drift!)
       AND optional FO-MAML co-adaptation (`base_lr > 0`)!
     - Non-zero finite analytic meta-gradients on ALL 6 `MetaGaugePlasticity` tensors
       (`log_eta`, 7-dim MERA+Surprise `curv_fc1`/`curv_fc2`, `raw_wilson_w`, `anchor_logit`)!
  2. Surprise-damped trust-region normalization (`tanh(ce_s)` blocks tiny-loss boilerplate explosions!)
  3. Mathematical ZERO future-token leakage in single-backward `MetaCurvatureTTTEngine` (`diff == 0.00e+00`)!
  4. Bit-identical base-weight restoration & untouched MERA/eq_block EMA buffers (`diff == 0.00e+00`)!
  5. Real 15-step Pure Meta-Plasticity (`base_lr == 0`) learning test:
     - Strictly reduces post-adaptation Query loss with ZERO change to base model weights!
  6. Real 2-process DDP All-Reduce verification for `MetaTTTModule` (pure Meta-Plasticity, `diff == 0.00e+00`)!
"""

from __future__ import annotations

import math
import os
import random
import socket
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from holonomy_lm.meta_ttt import (
    MetaCurvatureTTTEngine,
    MetaGaugePlasticity,
    MetaTTTConfig,
    MetaTTTModule,
    _rms_normalize_grad,
    _rms_normalize_grad_diff,
    meta_episode_forward,
)
from holonomy_lm.models import build_model


def test_bilevel_functional_call_gradients() -> None:
    """Verify exact analytic meta-grads in BOTH pure zero-drift mode (base frozen) AND FO-MAML mode!
    Includes ALL 9 V6 meta-parameter tensors (log_eta, curv_fc1/2, raw_wilson_w, anchor_logit,
    logit_momentum, raw_shield_frac, raw_shield_slope) on BOTH holonomy_v6 AND holonomy_full!
    """
    for arch, freeze_base in (("holonomy_v6", True), ("holonomy_full", True), ("holonomy_full", False)):
        torch.manual_seed(101)
        model = build_model(arch, preset="nano", vocab_size=320)
        with torch.no_grad():
            model.mera_ema_mean.fill_(-3.2)
            model.mera_ema_std.fill_(0.35)
            model.mera_ema_steps.fill_(100)
            for lyr in model.layers:
                if getattr(lyr.mixer, "gauge_proj", None) is not None:
                    lyr.mixer.gauge_proj.weight.mul_(2.5)

        for n, p in model.named_parameters():
            if freeze_base or ".mixer.macro_down." in n or ".mixer.macro_up." in n:
                p.requires_grad_(False)

        # Use corruption_shield_cutoff=0.0 on untrained random model so pi_s in (0, 1) stays differentiable!
        cfg = MetaTTTConfig(
            chunk_size=24,
            n_support_chunks=2,
            param_scope="all_mixers",
            base_inner_lr=5e-4,
            corruption_entropy_frac=0.60,
            corruption_shield_cutoff=0.0,
            use_momentum=True,
            learnable_shield=True,
            bf16=False,
        )
        plasticity = MetaGaugePlasticity(model, cfg)
        ep = torch.randint(0, 320, (2, 72))

        out = meta_episode_forward(model, plasticity, ep, cfg, measure_frozen_baseline=True)
        assert torch.isfinite(out["loss"]), f"Non-finite meta loss: {out['loss']}"
        out["loss"].backward()

        n_meta_tensors = 0
        for n, p in plasticity.named_parameters():
            n_meta_tensors += 1
            assert p.grad is not None, f"Missing meta-gradient on {arch}/plasticity.{n} (freeze_base={freeze_base})!"
            assert torch.isfinite(p.grad).all(), f"Non-finite meta-gradient on {arch}/plasticity.{n}!"
            assert float(p.grad.norm().item()) > 0.0, f"Zero meta-gradient on {arch}/plasticity.{n}!"
        assert n_meta_tensors == 10, f"Expected 10 V6 meta-parameter tensors, got {n_meta_tensors}"

        if freeze_base:
            assert all(p.grad is None for p in model.parameters()), "Frozen base params unexpectedly received grads!"
        else:
            n_mg = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all())
            assert n_mg > 20

        assert (model.mera_ema_steps == 100).all(), "MERA EMA buffers mutated during meta_episode_forward!"

    # Verify V5.1 backward-compat mode (use_momentum=False, learnable_shield=False -> 7 tensors)
    m_compat = build_model("holonomy_full", preset="nano", vocab_size=320)
    cfg_v51 = MetaTTTConfig(use_momentum=False, learnable_shield=False, bf16=False)
    p_v51 = MetaGaugePlasticity(m_compat, cfg_v51)
    assert len(list(p_v51.named_parameters())) == 7

    # Verify V5.1/V6 surprise-damping shrinks near-zero-loss noise gradients cleanly!
    g_raw = torch.randn(32, 32) * 1e-4
    g_undamped = _rms_normalize_grad(g_raw, clip_val=5.0, scale=1.0)
    g_damped = _rms_normalize_grad(g_raw, clip_val=5.0, scale=math.tanh(0.03))
    assert g_undamped is not None and g_damped is not None
    ratio = float(g_damped.norm().item() / g_undamped.norm().item())
    assert 0.025 <= ratio <= 0.035, f"Unexpected surprise damping ratio: {ratio}"
    # Verify V6.1 P0 C Fix: exact train-vs-online update operator identity + Reviewer 6.1 scalar counterexample!
    assert _rms_normalize_grad(torch.zeros(8, 8)) is None, "Zero gradient should return None (dead-guard fix!)"
    gc_ex = torch.tensor([1.0])
    gw10_ex = torch.tensor([-30.0])  # 10 * g_w where g_w = -3.0
    w_ex = torch.tensor(0.05, requires_grad=True)
    u_train_ex = _rms_normalize_grad_diff(gc_ex + w_ex * gw10_ex, clip_val=5.0, scale=0.9)
    u_online_ex = _rms_normalize_grad(gc_ex + (10.0 * 0.05) * torch.tensor([-3.0]), clip_val=5.0, scale=0.9)
    assert u_train_ex is not None and u_online_ex is not None
    assert float((u_train_ex.detach() - u_online_ex).abs().max().item()) < 1e-6, "P0 C scalar mismatch!"

    # Verify exact single-chunk parameter update match on a real holonomy_v6 model (cos == 1.000000)!
    torch.manual_seed(777)
    m_eq = build_model("holonomy_v6", preset="nano", vocab_size=128).eval()
    cfg_eq = MetaTTTConfig(
        chunk_size=24, n_support_chunks=1, param_scope="all_mixers",
        base_inner_lr=5e-4, corruption_entropy_frac=0.0, use_momentum=False,
        learnable_shield=False, refresh_cache_after_adapt=False, bf16=False,
    )
    pl_eq = MetaGaugePlasticity(m_eq, cfg_eq).eval()
    ep_eq = torch.randint(0, 128, (1, 48))
    sup_eq = ep_eq[:, :24]
    snap_eq = {n: p.detach().clone() for n, p in m_eq.named_parameters() if n in set(pl_eq.fast_names)}
    # Online engine 1-chunk step
    eng_eq = MetaCurvatureTTTEngine(m_eq, pl_eq, cfg_eq)
    with torch.no_grad():
        o_ev = m_eq(sup_eq, return_aux=True)
        ce_ev = float(torch.nn.functional.cross_entropy(o_ev["logits"][:, :-1].float().reshape(-1, 128), sup_eq[:, 1:].reshape(-1)).item())
        feat_eq, _, _ = pl_eq.extract_mera_features(m_eq, o_ev, [], torch.device("cpu"), chunk_nll=ce_ev)
        etas_eq, _ = pl_eq.compute_group_step_sizes(feat_eq, 1.0)
    eng_eq._configure_grad_flags()
    eng_eq._adapt_one_chunk(sup_eq, None, snap_eq, etas_eq, float(pl_eq.wilson_weight().item()), float(pl_eq.anchor_retention().item()))
    delta_online = {n: (p.detach() - snap_eq[n]).float() for n, p in eng_eq.fast_params}
    # Restore & compute train-style 2-grad merged normalization step
    with torch.no_grad():
        for n, p in eng_eq.fast_params:
            p.copy_(snap_eq[n])
    fast_t = [p for _, p in eng_eq.fast_params]
    o_tr = m_eq(sup_eq, return_aux=True)
    ce_tr = torch.nn.functional.cross_entropy(o_tr["logits"][:, :-1].float().reshape(-1, 128), sup_eq[:, 1:].reshape(-1))
    w_tr = 10.0 * o_tr["wilson_loss"].float()
    g_ce_t = torch.autograd.grad(ce_tr, fast_t, retain_graph=True, allow_unused=True)
    g_w_t = torch.autograd.grad(w_tr, fast_t, allow_unused=True)
    w_val = pl_eq.wilson_weight()
    rho_val = pl_eq.anchor_retention()
    damp_val = math.tanh(float(ce_tr.detach().item()))
    max_op_diff = 0.0
    for idx_p, (name, _) in enumerate(eng_eq.fast_params):
        gc_r, gw_r = g_ce_t[idx_p], g_w_t[idx_p]
        if gc_r is None and gw_r is None:
            continue
        gtot = (gc_r.detach().float() if gc_r is not None else 0.0) + (w_val * gw_r.detach().float() if gw_r is not None else 0.0)
        sd_t = _rms_normalize_grad_diff(gtot, cfg_eq.grad_clip, scale=damp_val)
        if sd_t is None:
            continue
        eta_p = etas_eq[pl_eq.param_to_group[name]]
        upd = snap_eq[name] - (eta_p * sd_t)
        d_tr = (rho_val * upd + (1.0 - rho_val) * snap_eq[name] - snap_eq[name]).detach().float()
        max_op_diff = max(max_op_diff, float((d_tr - delta_online[name]).abs().max().item()))
    assert max_op_diff < 1e-6, f"P0 C FAILED: train vs online Meta-TTT operator diverged: {max_op_diff}"

    print(
        f"[PASS] V6.1 Bi-Level functional_call gradients verified (ALL 10 V6 meta tensors live!) + "
        f"P0 C train==online exact parity (max_diff={max_op_diff:.2e}) + surprise damping={ratio:.4f}"
    )


def test_meta_engine_zero_leakage_and_weight_hygiene() -> None:
    """Prove single-backward V6 Damped-Momentum MetaCurvatureTTTEngine has EXACT 0.00e+00 future leakage!"""
    for arch in ("holonomy_v6", "holonomy_full"):
        torch.manual_seed(202)
        W = 32
        model = build_model(arch, preset="nano", vocab_size=320).eval()
        with torch.no_grad():
            model.mera_ema_mean.fill_(-3.0)
            model.mera_ema_std.fill_(0.4)
            model.mera_ema_steps.fill_(500)

        cfg = MetaTTTConfig(
            chunk_size=W,
            param_scope="all_mixers",
            base_inner_lr=5e-4,
            corruption_entropy_frac=0.0,
            use_momentum=True,
            learnable_shield=True,
            bf16=False,
        )
        plasticity = MetaGaugePlasticity(model, cfg).eval()
        eng = MetaCurvatureTTTEngine(model, plasticity, cfg)

        before_params = {n: p.detach().clone() for n, p in model.named_parameters()}
        before_req = {n: p.requires_grad for n, p in model.named_parameters()}

        x_a = torch.randint(0, 320, (1, 3 * W))
        x_b = x_a.clone()
        x_b[:, 2 * W :] = (x_b[:, 2 * W :] + 41) % 320
        x_c = x_a.clone()
        x_c[:, W : 2 * W] = (x_c[:, W : 2 * W] + 19) % 320

        res_a = eng.evaluate_sequence(x_a)
        res_b = eng.evaluate_sequence(x_b)
        res_c = eng.evaluate_sequence(x_c)

        for ci in (0, 1):
            for field in ("nll", "ppl", "kappa_before", "curv_z", "lr_mult", "gen_rms_before"):
                assert res_a["per_chunk"][ci][field] == res_b["per_chunk"][ci][field], (
                    f"Meta-TTT LEAKAGE ({arch}) C{ci}.{field}: {res_a['per_chunk'][ci][field]} != {res_b['per_chunk'][ci][field]}"
                )
        assert res_a["per_chunk"][0]["nll"] == res_c["per_chunk"][0]["nll"], f"Meta-TTT LEAKAGE ({arch}) C0 from C1!"
        assert res_a["per_chunk"][2]["nll"] != res_b["per_chunk"][2]["nll"]

        gen_ids, ginfo = eng.adapt_prefix_and_generate(x_a[:, : 2 * W], max_new_tokens=8, temperature=0.0)
        assert gen_ids.shape == (1, 2 * W + 8) and ginfo["mode"] == "meta_curvature_ttt"

        max_w_diff = max((p.detach() - before_params[n]).abs().max().item() for n, p in model.named_parameters())
        assert max_w_diff == 0.0, f"Base weights mutated after MetaCurvatureTTTEngine ({arch}): {max_w_diff}"
        for n, p in model.named_parameters():
            assert p.requires_grad == before_req[n]
        assert (model.mera_ema_steps == 500).all()
    print("[PASS] V6 Damped-Momentum MetaCurvatureTTTEngine ZERO leakage (diff=0.00e+00) on holonomy_v6 & holonomy_full!")


def test_pure_meta_plasticity_zero_drift_learning() -> None:
    """Prove 15 steps of Pure Zero-Drift Meta-Plasticity (`base_lr=0`) improves adaptation with 0.00 base drift!"""
    torch.manual_seed(303)
    rng = random.Random(303)
    model = build_model("holonomy_full", preset="nano", vocab_size=64)
    base_snap = {n: p.detach().clone() for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    cfg = MetaTTTConfig(
        chunk_size=24,
        n_support_chunks=2,
        param_scope="all_mixers",
        base_inner_lr=4e-4,
        corruption_entropy_frac=0.0,
        bf16=False,
    )
    plasticity = MetaGaugePlasticity(model, cfg)
    eta_init = plasticity.log_eta.detach().clone()

    def _make_structured_episode() -> torch.Tensor:
        vocab_sub = rng.sample(range(64), 12)
        seq = [vocab_sub[i % 12] for i in range(72)]
        return torch.tensor([seq], dtype=torch.long)

    opt = torch.optim.AdamW(list(plasticity.parameters()), lr=2e-2)

    test_ep = _make_structured_episode()
    with torch.enable_grad():
        pre_out = meta_episode_forward(model, plasticity, test_ep, cfg, measure_frozen_baseline=True)
    pre_qry_ce = pre_out["ce_qry"]

    for _ in range(15):
        ep = _make_structured_episode()
        opt.zero_grad(set_to_none=True)
        out = meta_episode_forward(model, plasticity, ep, cfg)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(plasticity.parameters(), 1.0)
        opt.step()

    with torch.enable_grad():
        post_out = meta_episode_forward(model, plasticity, test_ep, cfg, measure_frozen_baseline=True)
    post_qry_ce = post_out["ce_qry"]
    post_frz_ce = post_out["ce_qry_frozen"]
    eta_delta = (plasticity.log_eta.detach() - eta_init).abs().max().item()
    base_drift = max((p.detach() - base_snap[n]).abs().max().item() for n, p in model.named_parameters())

    assert base_drift == 0.0, f"Pure Meta-Plasticity modified base weights: drift={base_drift}"
    assert eta_delta > 1e-2, f"MetaGaugePlasticity log_eta failed to update: delta={eta_delta}"
    assert post_qry_ce < pre_qry_ce, f"Pure Meta-TTT failed to improve query loss: {pre_qry_ce:.3f} -> {post_qry_ce:.3f}"
    assert post_qry_ce < post_frz_ce
    print(
        f"[PASS] 15-step Pure Zero-Drift Meta-Plasticity verified: qry_ce {pre_qry_ce:.3f} -> {post_qry_ce:.3f} "
        f"(vs frozen={post_frz_ce:.3f}) | base_drift=0.00e+00 | max |Δlog_eta|={eta_delta:.3f}"
    )


def _meta_ddp_worker(rank: int, world_size: int, port: int, result_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(404)
        model = build_model("holonomy_full", preset="nano", vocab_size=128)
        for p in model.parameters():
            p.requires_grad_(False)
        cfg = MetaTTTConfig(chunk_size=16, n_support_chunks=2, corruption_entropy_frac=0.0, bf16=False)
        plast = MetaGaugePlasticity(model, cfg)
        wrap = MetaTTTModule(model, plast, cfg)
        ddp_wrap = DDP(wrap, find_unused_parameters=False)
        opt = torch.optim.AdamW(plast.parameters(), lr=5e-3)

        torch.manual_seed(500 + rank)
        opt.zero_grad(set_to_none=True)
        ep = torch.randint(0, 128, (1, 48))
        out = ddp_wrap(ep)
        out["loss"].backward()
        opt.step()

        max_diff = 0.0
        for p in ddp_wrap.module.parameters():
            ref = p.detach().clone()
            dist.broadcast(ref, src=0)
            max_diff = max(max_diff, (p.detach() - ref).abs().max().item())
        if rank == 1:
            result_queue.put(max_diff)
    finally:
        dist.destroy_process_group()


def test_meta_ttt_real_ddp_allreduce() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_meta_ddp_worker, args=(2, port, q), nprocs=2, join=True)
    max_diff = q.get(timeout=20)
    assert max_diff == 0.0, f"Meta-TTT DDP diverged across ranks: diff={max_diff}"
    print(f"[PASS] Real 2-process Pure Meta-Plasticity DDP All-Reduce verified (find_unused=False, diff={max_diff:.2e})!")


if __name__ == "__main__":
    test_bilevel_functional_call_gradients()
    test_meta_engine_zero_leakage_and_weight_hygiene()
    test_pure_meta_plasticity_zero_drift_learning()
    test_meta_ttt_real_ddp_allreduce()
    print("\nALL HOLONOMY-LM V5.1 META-TTT TESTS PASSED!")

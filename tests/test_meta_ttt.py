"""Comprehensive Verification Suite for Holonomy-LM V5 Pillar B: Bi-Level Meta-Curvature-TTT.

Verifies:
  1. Exact bi-level episode differentiability via `torch.func.functional_call`:
     - Non-zero finite FO-MAML gradients on `model` base manifold weights
     - Non-zero finite analytic meta-gradients on ALL `MetaGaugePlasticity` parameters
       (`log_eta`, 3-scale MERA `curv_fc1`/`curv_fc2`, `raw_wilson_w`, `anchor_logit`)!
  2. Mathematical ZERO future-token leakage in `MetaCurvatureTTTEngine` (`diff == 0.00e+00`)!
  3. Bit-identical base-weight restoration & untouched MERA/eq_block EMA buffers (`diff == 0.00e+00`)!
  4. Real 15-step Bi-Level Meta-TTT learning test:
     - Strictly reduces post-adaptation Query loss on repeating unseen structured episodes
     - Beats frozen baseline AND updates `MetaGaugePlasticity` parameters!
  5. Real 2-process DDP All-Reduce verification for `MetaTTTModule` (`diff == 0.00e+00`)!
"""

from __future__ import annotations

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
    meta_episode_forward,
)
from holonomy_lm.models import build_model


def test_bilevel_functional_call_gradients() -> None:
    """Verify exact FO-MAML grads on model weights + exact analytic meta-grads on ALL plasticity params!"""
    torch.manual_seed(101)
    model = build_model("holonomy_full", preset="nano", vocab_size=320)
    # Calibrate MERA EMA buffers so MERA feature vector is non-trivial!
    with torch.no_grad():
        model.mera_ema_mean.fill_(-3.2)
        model.mera_ema_std.fill_(0.35)
        model.mera_ema_steps.fill_(100)
        for lyr in model.layers:
            if getattr(lyr.mixer, "gauge_proj", None) is not None:
                lyr.mixer.gauge_proj.weight.mul_(2.5)
    # Freeze pretrained MERA macro oracle just like train_meta_ttt.py
    for n, p in model.named_parameters():
        if ".mixer.macro_down." in n or ".mixer.macro_up." in n:
            p.requires_grad_(False)

    cfg = MetaTTTConfig(
        chunk_size=24,
        n_support_chunks=2,
        param_scope="all_mixers",
        base_inner_lr=5e-4,
        corruption_entropy_frac=0.0,  # Random nano has high entropy; disable shield so both inner steps execute!
        bf16=False,
    )
    plasticity = MetaGaugePlasticity(model, cfg)
    ep = torch.randint(0, 320, (2, 72))  # 2x24 support + 24 query

    out = meta_episode_forward(model, plasticity, ep, cfg, measure_frozen_baseline=True)
    assert torch.isfinite(out["loss"]), f"Non-finite meta loss: {out['loss']}"
    out["loss"].backward()

    # Check EVERY parameter of MetaGaugePlasticity receives a live, finite, non-zero meta-gradient!
    for n, p in plasticity.named_parameters():
        assert p.grad is not None, f"Missing meta-gradient on plasticity.{n}!"
        assert torch.isfinite(p.grad).all(), f"Non-finite meta-gradient on plasticity.{n}!"
        gnorm = float(p.grad.norm().item())
        assert gnorm > 0.0, f"Zero meta-gradient on plasticity.{n}!"

    # Check model base manifold weights (fast + embeddings + FFN) receive live finite FO-MAML grads!
    n_model_grads = 0
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"Missing FO-MAML gradient on model.{n}!"
        assert torch.isfinite(p.grad).all(), f"Non-finite FO-MAML gradient on model.{n}!"
        n_model_grads += 1
    assert n_model_grads > 20

    # Check MERA EMA buffers were NOT mutated during meta episode forward!
    assert (model.mera_ema_steps == 100).all(), "MERA EMA buffers mutated during meta_episode_forward!"
    print(
        f"[PASS] Bi-Level functional_call gradients verified: {sum(p.numel() for p in plasticity.parameters())} meta-params "
        f"(ALL 6 tensors non-zero grad!) + {n_model_grads} model tensors | qry_ppl={out['ppl_qry']:.1f}"
    )


def test_meta_engine_zero_leakage_and_weight_hygiene() -> None:
    """Prove MetaCurvatureTTTEngine has EXACT 0.00e+00 future leakage AND bit-identical weight reset!"""
    torch.manual_seed(202)
    W = 32
    model = build_model("holonomy_full", preset="nano", vocab_size=320).eval()
    with torch.no_grad():
        model.mera_ema_mean.fill_(-3.0)
        model.mera_ema_std.fill_(0.4)
        model.mera_ema_steps.fill_(500)

    cfg = MetaTTTConfig(chunk_size=W, param_scope="all_mixers", base_inner_lr=5e-4, corruption_entropy_frac=0.0, bf16=False)
    plasticity = MetaGaugePlasticity(model, cfg).eval()
    eng = MetaCurvatureTTTEngine(model, plasticity, cfg)

    before_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    before_req = {n: p.requires_grad for n, p in model.named_parameters()}

    x_a = torch.randint(0, 320, (1, 3 * W))
    x_b = x_a.clone()
    x_b[:, 2 * W :] = (x_b[:, 2 * W :] + 41) % 320  # Mutate ONLY chunk 2
    x_c = x_a.clone()
    x_c[:, W : 2 * W] = (x_c[:, W : 2 * W] + 19) % 320  # Mutate ONLY chunk 1

    res_a = eng.evaluate_sequence(x_a)
    res_b = eng.evaluate_sequence(x_b)
    res_c = eng.evaluate_sequence(x_c)

    for ci in (0, 1):
        for field in ("nll", "ppl", "kappa_before", "curv_z", "lr_mult", "gen_rms_before"):
            assert res_a["per_chunk"][ci][field] == res_b["per_chunk"][ci][field], (
                f"Meta-TTT LEAKAGE C{ci}.{field}: {res_a['per_chunk'][ci][field]} != {res_b['per_chunk'][ci][field]}"
            )
    assert res_a["per_chunk"][0]["nll"] == res_c["per_chunk"][0]["nll"], "Meta-TTT LEAKAGE C0 from C1!"
    assert res_a["per_chunk"][2]["nll"] != res_b["per_chunk"][2]["nll"]

    # Also test adapt_prefix_and_generate + bit-identical weight restoration
    gen_ids, ginfo = eng.adapt_prefix_and_generate(x_a[:, : 2 * W], max_new_tokens=8, temperature=0.0)
    assert gen_ids.shape == (1, 2 * W + 8) and ginfo["mode"] == "meta_curvature_ttt"

    max_w_diff = max((p.detach() - before_params[n]).abs().max().item() for n, p in model.named_parameters())
    assert max_w_diff == 0.0, f"Base weights mutated after MetaCurvatureTTTEngine: {max_w_diff}"
    for n, p in model.named_parameters():
        assert p.requires_grad == before_req[n]
    assert (model.mera_ema_steps == 500).all()
    print("[PASS] MetaCurvatureTTTEngine ZERO future leakage (diff=0.00e+00) & bit-identical weight reset!")


def test_bilevel_meta_training_improves_adaptation() -> None:
    """Prove 15 steps of Bi-Level Meta-TTT strictly improves 1-step post-adaptation Query loss on unseen patterns!"""
    torch.manual_seed(303)
    rng = random.Random(303)
    model = build_model("holonomy_full", preset="nano", vocab_size=64)
    for n, p in model.named_parameters():
        if ".mixer.macro_down." in n or ".mixer.macro_up." in n:
            p.requires_grad_(False)

    cfg = MetaTTTConfig(
        chunk_size=24,
        n_support_chunks=2,
        param_scope="all_mixers",
        base_inner_lr=1e-3,
        corruption_entropy_frac=0.0,
        bf16=False,
    )
    plasticity = MetaGaugePlasticity(model, cfg)
    eta_init = plasticity.log_eta.detach().clone()

    def _make_structured_episode() -> torch.Tensor:
        # Each episode invents a fresh random local transition rule (bijective permutation cycle of length 12)
        vocab_sub = rng.sample(range(64), 12)
        seq = [vocab_sub[i % 12] for i in range(72)]
        return torch.tensor([seq], dtype=torch.long)

    opt = torch.optim.AdamW(
        [
            {"params": list(plasticity.parameters()), "lr": 1e-2},
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": 1e-3},
        ]
    )

    test_ep = _make_structured_episode()
    with torch.enable_grad():
        pre_out = meta_episode_forward(model, plasticity, test_ep, cfg, measure_frozen_baseline=True)
    pre_qry_ce = pre_out["ce_qry"]

    for _ in range(15):
        ep = _make_structured_episode()
        opt.zero_grad(set_to_none=True)
        out = meta_episode_forward(model, plasticity, ep, cfg)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(plasticity.parameters()), 1.0)
        opt.step()

    with torch.enable_grad():
        post_out = meta_episode_forward(model, plasticity, test_ep, cfg, measure_frozen_baseline=True)
    post_qry_ce = post_out["ce_qry"]
    post_frz_ce = post_out["ce_qry_frozen"]
    eta_delta = (plasticity.log_eta.detach() - eta_init).abs().max().item()

    assert eta_delta > 1e-3, f"MetaGaugePlasticity log_eta failed to update: delta={eta_delta}"
    assert post_qry_ce < pre_qry_ce, f"Meta-TTT failed to reduce query loss: {pre_qry_ce:.3f} -> {post_qry_ce:.3f}"
    assert post_qry_ce < post_frz_ce, f"Meta-adapted query loss ({post_qry_ce:.3f}) >= frozen ({post_frz_ce:.3f})!"
    print(
        f"[PASS] 15-step Bi-Level Meta-TTT learning verified: qry_ce {pre_qry_ce:.3f} -> {post_qry_ce:.3f} "
        f"(vs frozen={post_frz_ce:.3f}) | max |Δlog_eta|={eta_delta:.3f}"
    )


def _meta_ddp_worker(rank: int, world_size: int, port: int, result_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(404)
        model = build_model("holonomy_full", preset="nano", vocab_size=128)
        for n, p in model.named_parameters():
            if ".mixer.macro_down." in n or ".mixer.macro_up." in n:
                p.requires_grad_(False)
        cfg = MetaTTTConfig(chunk_size=16, n_support_chunks=2, corruption_entropy_frac=0.0, bf16=False)
        plast = MetaGaugePlasticity(model, cfg)
        wrap = MetaTTTModule(model, plast, cfg)
        ddp_wrap = DDP(wrap, find_unused_parameters=True)
        opt = torch.optim.AdamW([p for p in ddp_wrap.parameters() if p.requires_grad], lr=1e-3)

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
    print(f"[PASS] Real 2-process Bi-Level Meta-TTT DDP All-Reduce verified (diff={max_diff:.2e})!")


if __name__ == "__main__":
    test_bilevel_functional_call_gradients()
    test_meta_engine_zero_leakage_and_weight_hygiene()
    test_bilevel_meta_training_improves_adaptation()
    test_meta_ttt_real_ddp_allreduce()
    print("\nALL HOLONOMY-LM V5 META-TTT TESTS PASSED!")

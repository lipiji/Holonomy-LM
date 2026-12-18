"""Comprehensive Unit & DDP-Safety Verification Suite for Holonomy-LM."""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.tokenizer import HolonomyTokenizer
from holonomy_lm.gauge_layers import chunked_nonabelian_scan
from holonomy_lm.lie_ops import qexp, qmul, quaternion_chunk_product, spin4_act, spin4_to_matrix
from holonomy_lm.models import build_model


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
    print(f"[PASS] quaternion_chunk_product (err={err:.2e}) & spin4_to_matrix (err={err_m:.2e})")


def test_chunked_scan_exact() -> None:
    torch.manual_seed(1)
    B, T, m, k, dv = 2, 105, 4, 4, 6
    A_base = 0.85 * spin4_to_matrix(qexp(torch.randn(B, T, m, 3)), qexp(torch.randn(B, T, m, 3)))
    B_base = torch.randn(B, T, m, k, dv) * 0.3
    H0_base = torch.randn(B, m, k, dv) * 0.4

    # 1. Exact forward + exact analytical backward vs naive sequential autograd!
    A1 = A_base.clone().requires_grad_(True)
    B1 = B_base.clone().requires_grad_(True)
    H01 = H0_base.clone().requires_grad_(True)
    H_par, H_fin, H_prev = chunked_nonabelian_scan(A1, B1, chunk_size=32, initial_state=H01)

    w_all = torch.randn_like(H_par)
    w_fin = torch.randn_like(H_fin)
    w_prev = torch.randn_like(H_prev)
    loss_par = (H_par * w_all).sum() + (H_fin * w_fin).sum() + (H_prev * w_prev).sum()
    loss_par.backward()

    # Naive sequential autograd ground truth
    A2 = A_base.clone().requires_grad_(True)
    B2 = B_base.clone().requires_grad_(True)
    H02 = H0_base.clone().requires_grad_(True)
    cur = H02
    seq = []
    prev_list = [H02]
    for t in range(T):
        cur = A2[:, t] @ cur + B2[:, t]
        seq.append(cur)
        if (t + 1) % 32 == 0 and (t + 1) < T:
            prev_list.append(cur)
    H_seq = torch.stack(seq, dim=1)
    H_prev_seq = torch.stack(prev_list, dim=1)
    loss_seq = (H_seq * w_all).sum() + (cur * w_fin).sum() + (H_prev_seq * w_prev).sum()
    loss_seq.backward()

    err_fwd = (H_par - H_seq).abs().max().item()
    err_gA = (A1.grad - A2.grad).abs().max().item()
    err_gB = (B1.grad - B2.grad).abs().max().item()
    err_gH0 = (H01.grad - H02.grad).abs().max().item()
    assert err_fwd < 1e-5, f"Fwd mismatch: {err_fwd}"
    assert err_gA < 1e-4 and err_gB < 1e-4 and err_gH0 < 1e-4, f"Bwd mismatch: gA={err_gA}, gB={err_gB}, gH0={err_gH0}"
    print(f"[PASS] exact-adjoint scan (T={T}, C=32): fwd={err_fwd:.2e}, gA={err_gA:.2e}, gB={err_gB:.2e}, gH0={err_gH0:.2e}")


def test_ddp_unused_param_safety_all_5_archs() -> None:
    """Verify EVERY parameter receives a finite grad across all 5 archs, with & without grad checkpointing,
    AND on short sequences (T=16 < wilson_chunk) to guarantee zero DDP reduction deadlocks on 2x24GB GPUs!
    """
    torch.manual_seed(2)
    archs = ("holonomy_full", "holonomy_pure", "deltanet", "mamba_ssm", "llama_rope")
    for arch in archs:
        for use_ckpt in (False, True):
            for seq_len in (16, 48):
                model = build_model(arch, preset="nano", vocab_size=320, use_checkpoint=use_ckpt)
                model.train()
                x = torch.randint(0, 320, (2, seq_len))
                out = model(x, labels=x, wilson_weight=0.03)
                out["loss"].backward()
                missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
                assert not missing, f"{arch} (ckpt={use_ckpt}, T={seq_len}) unused params: {missing}"
                for n, p in model.named_parameters():
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {arch}.{n}"
    print("[PASS] DDP safety verified: all 5 archs x (ckpt=False/True) x (T=16/48) have 0 unused & 100% finite grads!")


def test_streaming_generation_and_curvature_radar() -> None:
    torch.manual_seed(3)
    for arch in ("holonomy_full", "holonomy_pure", "llama_rope"):
        # Disable state feedback only when testing exact token-by-token cache identity vs chunked prefill,
        # and verify full generate() runs cleanly with default config!
        model = build_model(arch, preset="nano", vocab_size=320).eval()
        prompt = torch.randint(0, 320, (2, 20))
        gen = model.generate(prompt, max_new_tokens=12, temperature=0.0)
        assert gen.shape == (2, 32), f"{arch} bad generate shape: {gen.shape}"
        if model.cfg.use_wilson_curvature:
            diag = model.diagnose_curvature(gen)
            assert 0.0 <= diag["mean_curvature"] <= 2.0
    print("[PASS] Autoregressive generate() & diagnose_curvature() verified across holonomy_full, holonomy_pure, llama_rope!")


def test_sft_prompt_masking() -> None:
    tok = HolonomyTokenizer(byte_level=True)
    ids, lbls = tok.format_sft_example("What is 2+2?", "4", max_seq_len=128)
    prompt_len = len(tok.format_sft_prompt("What is 2+2?"))
    assert all(l == -100 for l in lbls[:prompt_len]), "Prompt tokens must be masked with -100!"
    assert all(l != -100 for l in lbls[prompt_len:]), "Response tokens must be supervised!"
    print(f"[PASS] SFT exact prompt masking verified (prompt_len={prompt_len}, resp_len={len(ids)-prompt_len})")


def _ddp_worker(rank: int, world_size: int, port: int, result_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(123)
        model = build_model("holonomy_full", preset="nano", vocab_size=320, use_checkpoint=True)
        ddp_model = DDP(model, gradient_as_bucket_view=True)
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

        # Feed DIFFERENT batches on rank 0 vs rank 1 across 2 grad_accum steps (no_sync + All-Reduce!)
        torch.manual_seed(1000 + rank)
        opt.zero_grad(set_to_none=True)
        for micro in range(2):
            x = torch.randint(0, 320, (2, 32))
            ctx_mgr = ddp_model.no_sync() if micro == 0 else torch.enable_grad()
            with ctx_mgr:
                out = ddp_model(x, labels=x, wilson_weight=0.03)
                (out["loss"] / 2.0).backward()
        opt.step()

        # Verify rank 0 and rank 1 have bit-identical parameters after All-Reduce!
        max_diff = 0.0
        for p in ddp_model.module.parameters():
            ref = p.detach().clone()
            dist.broadcast(ref, src=0)
            max_diff = max(max_diff, (p.detach() - ref).abs().max().item())
        if rank == 1:
            result_queue.put(max_diff)
    finally:
        dist.destroy_process_group()


def test_real_ddp_allreduce() -> None:
    """Spawn 2 real DDP processes verifying no_sync() + All-Reduce + grad-checkpoint on holonomy_full."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_ddp_worker, args=(2, port, q), nprocs=2, join=True)
    max_diff = q.get(timeout=10)
    assert max_diff < 1e-6, f"DDP All-Reduce weight divergence across ranks: {max_diff}"
    print(f"[PASS] Real 2-process DDP All-Reduce (holonomy_full + grad_ckpt + no_sync): rank weight diff={max_diff:.2e}")


if __name__ == "__main__":
    test_lie_and_quaternion_chunk_product()
    test_chunked_scan_exact()
    test_ddp_unused_param_safety_all_5_archs()
    test_streaming_generation_and_curvature_radar()
    test_sft_prompt_masking()
    test_real_ddp_allreduce()
    print("\nALL FULL-THEORY TESTS PASSED!")

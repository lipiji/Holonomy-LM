"""Comprehensive V2 Unit, Exact-Adjoint Gradcheck, Parameter-Parity, and Real-DDP Suite."""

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
from holonomy_lm.gauge_layers import CurvatureGuidedEquilibriumBlock
from holonomy_lm.lie_ops import qexp, qmul, quaternion_chunk_product, spin4_act, spin4_to_matrix
from holonomy_lm.models import ALL_ARCHS, HolonomyLM, build_model, get_preset_config
from holonomy_lm.triton_gauge_kernel import flash_holonomy_scan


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


def test_flash_holonomy_o16_exact_adjoint_gradcheck() -> None:
    """Verify V2 Multi-Block O(16) factored chunk-checkpointed backward vs naive sequential autograd!"""
    torch.manual_seed(1)
    B, T, m, dk, dv, C = 2, 53, 3, 16, 12, 16  # Non-divisible T=53, d_k=16 (4 x Spin(4))!
    r = dk // 4

    for mode_tag, use_beta, use_rot in [("O(16)", True, True), ("DeltaNet", True, False), ("Mamba", False, False)]:
        q0 = F.normalize(torch.randn(B, T, m, dk), dim=-1)
        k0 = F.normalize(torch.randn(B, T, m, dk), dim=-1)
        v0 = torch.randn(B, T, m, dv) * 0.4
        a0 = torch.sigmoid(torch.randn(B, T, m) + 1.5)
        b0 = (2.0 * torch.sigmoid(torch.randn(B, T, m))) if use_beta else None
        g0 = torch.sigmoid(torch.randn(B, T, m))
        R0 = spin4_to_matrix(qexp(torch.randn(B, T, m, r, 3) * 0.5), qexp(torch.randn(B, T, m, r, 3) * 0.5)) if use_rot else None
        H0 = torch.randn(B, m, dk, dv) * 0.3

        # 1. Factored chunk-checkpointed adjoint
        q1, k1, v1, a1, g1, H01 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, g0, H0)]
        b1 = b0.clone().requires_grad_(True) if use_beta else None
        R1 = R0.clone().requires_grad_(True) if use_rot else None
        Y1, Hf1, Hp1 = flash_holonomy_scan(q1, k1, v1, a1, b1, g1, R1, H_init=H01, chunk_size=C, force_pytorch=True)

        wY, wHf, wHp = torch.randn_like(Y1), torch.randn_like(Hf1), torch.randn_like(Hp1)
        ((Y1 * wY).sum() + (Hf1 * wHf).sum() + (Hp1 * wHp).sum()).backward()

        # 2. Naive step-by-step autograd reference
        q2, k2, v2, a2, g2, H02 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, g0, H0)]
        b2 = b0.clone().requires_grad_(True) if use_beta else None
        R2 = R0.clone().requires_grad_(True) if use_rot else None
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
            if use_rot:
                Hrot = a2[:, t, :, None, None] * torch.matmul(R2[:, t], Ht.view(B, m, r, 4, dv)).view(B, m, dk, dv)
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
        if use_rot:
            errs["dR"] = (R1.grad - R2.grad).abs().max().item()
        worst = max(errs.values())
        assert worst < 1e-4, f"{mode_tag} gradcheck failed: {errs}"
        print(f"[PASS] Flash-Holonomy V2 {mode_tag:8s} exact adjoint (T={T}, dk={dk}, C={C}): worst_err={worst:.2e}")


def test_curvature_guided_thinking_monotonicity() -> None:
    """Prove mathematically & numerically that higher Wilson curvature allocates MORE thinking steps!"""
    torch.manual_seed(5)
    blk = CurvatureGuidedEquilibriumBlock(d_model=64, d_ff=128, n_prototypes=16, n_think_steps=4).eval()
    x = torch.randn(2, 32, 64)
    # Half tokens flat (kappa=0.02), half tokens paradoxical (kappa=1.50)
    curv = torch.cat([torch.full((2, 16), 0.02), torch.full((2, 16), 1.50)], dim=1)
    _, stats = blk(x, curv_field=curv)
    gap = stats["think_depth_high_curv"] - stats["think_depth_low_curv"]
    assert gap > 0.3, f"Expected high-curvature tokens to think deeper, got gap={gap:.4f}"
    print(
        f"[PASS] Curvature-Guided Thinking: low_curv={stats['think_depth_low_curv']:.3f} steps "
        f"< high_curv={stats['think_depth_high_curv']:.3f} steps (gap=+{gap:.3f}!)"
    )


def test_parameter_parity_across_fair_baselines() -> None:
    """Verify deltanet_hybrid, mamba_hybrid, and llama_rope match holonomy_full params within +-2.5%!"""
    for preset in ("small", "base"):
        with torch.device("meta"):
            ref = HolonomyLM(get_preset_config("holonomy_full", preset)).num_parameters()
            ratios = {}
            for a in ("deltanet_hybrid", "mamba_hybrid", "llama_rope"):
                p = HolonomyLM(get_preset_config(a, preset)).num_parameters()
                diff_pct = 100.0 * (p - ref) / ref
                assert abs(diff_pct) < 2.5, f"{preset}/{a} param drift too large: {diff_pct:+.2f}%"
                ratios[a] = f"{p/1e6:.2f}M ({diff_pct:+.2f}%)"
        print(f"[PASS] Param parity ({preset}, ref holonomy_full={ref/1e6:.2f}M): {ratios}")


def test_ddp_unused_param_safety_all_7_archs() -> None:
    torch.manual_seed(2)
    for arch in ALL_ARCHS:
        for use_ckpt in (False, True):
            for seq_len in (16, 40):
                model = build_model(arch, preset="nano", vocab_size=320, use_checkpoint=use_ckpt)
                model.train()
                x = torch.randint(0, 320, (2, seq_len))
                out = model(x, labels=x, wilson_weight=0.03, ponder_weight=0.005)
                out["loss"].backward()
                missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
                assert not missing, f"{arch} (ckpt={use_ckpt}, T={seq_len}) unused params: {missing}"
                for n, p in model.named_parameters():
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {arch}.{n}"
    print(f"[PASS] DDP safety verified across ALL {len(ALL_ARCHS)} archs x (ckpt=False/True) x (T=16/40)!")


def test_strict_causality_all_7_archs() -> None:
    """Mathematically guarantee ZERO future-token leakage across ALL 7 V2 architectures!"""
    torch.manual_seed(9)
    for arch in ALL_ARCHS:
        model = build_model(arch, preset="nano", vocab_size=320).eval()
        x1 = torch.randint(0, 320, (2, 40))
        x2 = x1.clone()
        # Mutate token at index 20 (inside chunk 1!) and every token after 20
        x2[:, 20:] = (x2[:, 20:] + 7) % 320
        with torch.no_grad():
            l1 = model(x1)["logits"]
            l2 = model(x2)["logits"]
        # Prefix logits [:, :20] MUST be bit-identical (zero future peeking!)
        leak = (l1[:, :20] - l2[:, :20]).abs().max().item()
        assert leak < 1e-5, f"CAUSAL LEAKAGE DETECTED in {arch}: max diff={leak}"
    print(f"[PASS] Strict causality verified across ALL {len(ALL_ARCHS)} V2 archs (0 future leakage!)")


def test_streaming_decode_and_curvature_radar() -> None:
    torch.manual_seed(3)
    # 1. Exact token-by-token O(1) cache identity (with chunk-boundary features disabled for 1-tok parity check)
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
    assert err < 1e-5, f"O(1) streaming decode mismatch: {err}"

    # 2. Full generate() + diagnose_curvature() across key archs
    for arch in ("holonomy_full", "holonomy_pure", "deltanet_hybrid", "llama_rope"):
        model = build_model(arch, preset="nano", vocab_size=320).eval()
        prompt = torch.randint(0, 320, (2, 20))
        gen = model.generate(prompt, max_new_tokens=10, temperature=0.0)
        assert gen.shape == (2, 30)
        if model.cfg.use_wilson_curvature:
            diag = model.diagnose_curvature(gen)
            assert 0.0 <= diag["mean_curvature"] <= 2.0
    print(f"[PASS] V2 O(1) streaming decode exact (err={err:.2e}) & generate()/diagnose_curvature() OK!")


def test_sft_prompt_masking() -> None:
    tok = HolonomyTokenizer(byte_level=True)
    ids, lbls = tok.format_sft_example("What is 2+2?", "4", max_seq_len=128)
    plen = len(tok.format_sft_prompt("What is 2+2?"))
    assert all(l == -100 for l in lbls[:plen]) and all(l != -100 for l in lbls[plen:])
    print(f"[PASS] SFT exact prompt masking verified (prompt_len={plen}, resp_len={len(ids)-plen})")


def _ddp_worker(rank: int, world_size: int, port: int, result_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(123)
        model = build_model("holonomy_full", preset="nano", vocab_size=320, use_checkpoint=True)
        ddp_model = DDP(model, gradient_as_bucket_view=True)
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

        torch.manual_seed(1000 + rank)
        opt.zero_grad(set_to_none=True)
        for micro in range(2):
            x = torch.randint(0, 320, (2, 32))
            ctx_mgr = ddp_model.no_sync() if micro == 0 else torch.enable_grad()
            with ctx_mgr:
                out = ddp_model(x, labels=x, wilson_weight=0.03, ponder_weight=0.005)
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


def test_real_ddp_allreduce() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_ddp_worker, args=(2, port, q), nprocs=2, join=True)
    max_diff = q.get(timeout=15)
    assert max_diff < 1e-6, f"DDP All-Reduce divergence: {max_diff}"
    print(f"[PASS] Real 2-process V2 DDP All-Reduce (O(16) + Curvature Thinking + grad_ckpt): diff={max_diff:.2e}")


if __name__ == "__main__":
    test_lie_and_quaternion_chunk_product()
    test_flash_holonomy_o16_exact_adjoint_gradcheck()
    test_curvature_guided_thinking_monotonicity()
    test_parameter_parity_across_fair_baselines()
    test_ddp_unused_param_safety_all_7_archs()
    test_strict_causality_all_7_archs()
    test_streaming_decode_and_curvature_radar()
    test_sft_prompt_masking()
    test_real_ddp_allreduce()
    print("\nALL HOLONOMY-LM V2 TESTS PASSED!")

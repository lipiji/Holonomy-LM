"""GPU Server Self-Check (V5): Verify Quaternion-Direct Zero-Matrix & Matrix Dual-Fiber Triton
Flash-Holonomy Kernels vs Exact PyTorch Reference and benchmark real CUDA forward+backward speedup!

Safely skips on CPU-only dev machines; automatically runs in Stage 0 of `scripts/launch_ddp.sh` on GPU servers.
"""

from __future__ import annotations

import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest import SkipTest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from holonomy_lm.lie_ops import qexp, quaternion_prefix_product, spin4_to_matrix
from holonomy_lm.triton_gauge_kernel import (
    capture_v7_scan,
    flash_closed_loop_spin4_scan,
    flash_dual_key_scan,
    flash_holonomy_quat_scan,
    flash_holonomy_scan,
    flash_quaternion_prefix_product,
    flash_quaternion_prefix_product_pair,
    is_triton_enabled,
    is_triton_prefix_enabled,
)


def _require_triton_result(tensor: torch.Tensor) -> None:
    """Catch silent fallback before comparing two copies of the same reference."""
    backend = type(tensor.grad_fn).__name__
    if not backend.startswith("_Triton"):
        raise RuntimeError(f"Expected a Triton scan, got {backend}")


def test_v7_backend_guard_rejects_pytorch():
    import pytest

    gen = torch.zeros(1, 2, 1, 6, requires_grad=True)
    unit = gen.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(1, 2, 1, 4)
    ql, *_ = flash_closed_loop_spin4_scan(gen, unit, unit, torch.ones(1, 2, 1), force_pytorch=True)
    with pytest.raises(RuntimeError, match="Expected a Triton scan"):
        _require_triton_result(ql)


def test_v7_triton_zero_generator():
    if not torch.cuda.is_available():
        raise SkipTest("CUDA unavailable")
    gen = torch.zeros(1, 2, 3, 6, device="cuda", requires_grad=True)
    if not is_triton_prefix_enabled(gen):
        raise SkipTest("Triton unavailable or disabled")
    unit = gen.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(1, 2, 3, 4)
    ql, qr, cl, cr = flash_closed_loop_spin4_scan(gen, unit, unit, gen.new_ones(1, 2, 3))
    _require_triton_result(ql)
    for q in (ql, qr, cl, cr):
        torch.testing.assert_close(q, unit)
    (ql.sum() + qr.sum()).backward()
    torch.testing.assert_close(gen.grad, torch.full_like(gen, 2.0))


def test_v7_triton_long_adjoint():
    """Compare both Triton variants with the FP32 reference at the LM sequence length."""
    if not torch.cuda.is_available():
        raise SkipTest("CUDA unavailable")
    rng = torch.Generator(device="cuda").manual_seed(731)
    shape = (2, 1024, 13)  # exercises masked lanes in the last block as well

    def randn(*suffix):
        return torch.randn(*shape, *suffix, generator=rng, device="cuda")

    # Moderate nonzero feedback keeps this a numerical parity test, separate
    # from measurements of runaway amplification on actual training batches.
    inputs = (randn(6) * 0.15, F.normalize(randn(4), dim=-1),
              F.normalize(randn(4), dim=-1), randn() * 0.1)
    if not is_triton_prefix_enabled(inputs[0]):
        raise SkipTest("Triton unavailable or disabled")
    weights = tuple(randn(4) / shape[1] ** 0.5 for _ in range(4))

    def run(force_pytorch, capture):
        args = tuple(x.clone().requires_grad_() for x in inputs)
        events = {}
        with capture_v7_scan(events.__setitem__) if capture else nullcontext():
            outputs = flash_closed_loop_spin4_scan(*args, force_pytorch=force_pytorch)
        if not force_pytorch:
            _require_triton_result(outputs[0])
        grads = torch.autograd.grad(outputs, args, weights)
        trace = events["backward"]["adjoint"] if capture else None
        return (*outputs, *grads), trace

    ref, ref_trace = run(True, True)
    bare, _ = run(False, False)
    observed, trace = run(False, True)
    for got, original, expected in zip(observed, bare, ref):
        torch.testing.assert_close(got, original, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got, expected, atol=2e-4, rtol=1e-3)
        torch.testing.assert_close(original, expected, atol=2e-4, rtol=1e-3)
    torch.testing.assert_close(trace, ref_trace, atol=2e-4, rtol=1e-3)

    # A bad incoming gradient should first affect the carry of this transition,
    # then propagate to earlier tokens in the same batch and block only.
    weights[3][1, 765, -1, 2] = float("nan")
    _, bad_trace = run(False, True)
    expected_bad = torch.zeros_like(trace, dtype=torch.bool)
    expected_bad[1, :766, -1] = True
    assert torch.equal(~torch.isfinite(bad_trace), expected_bad)


def main() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] No CUDA GPU detected. Triton kernels were not tested.")
        return

    dev = torch.device("cuda:0")
    probe = torch.empty(1, 2, 1, 16, device=dev)
    if not is_triton_enabled(probe, dk=16) or not is_triton_prefix_enabled(probe):
        print("[SKIP] Triton unavailable or disabled by HOLONOMY_NO_TRITON / HOLONOMY_DISABLE_TRITON.")
        return

    torch.manual_seed(0)
    B, T, m, dk, dv, C = 2, 137, 4, 16, 48, 32
    r = dk // 4

    modes = [
        ("O(16) Full", True, m),
        ("Dual-Fiber", True, m // 2),
        ("DeltaNet", True, 0),
        ("Mamba", False, 0),
    ]

    # ------------------------------------------------------------------
    # 1. Verify V5 Quaternion-Direct Zero-Matrix Triton CUDA Kernel
    #    against exact PyTorch matrix-reference autograd (all 9 grads!)
    # ------------------------------------------------------------------
    for mode_tag, use_beta, m_rot in modes:
        q0 = F.normalize(torch.randn(B, T, m, dk, device=dev), dim=-1)
        k0 = F.normalize(torch.randn(B, T, m, dk, device=dev), dim=-1)
        v0 = torch.randn(B, T, m, dv, device=dev) * 0.4
        a0 = torch.sigmoid(torch.randn(B, T, m, device=dev) + 1.5)
        b0 = (2.0 * torch.sigmoid(torch.randn(B, T, m, device=dev))) if use_beta else None
        g0 = torch.sigmoid(torch.randn(B, T, m, device=dev))
        qL0 = qexp(torch.randn(B, T, m_rot, r, 3, device=dev) * 0.4) if m_rot > 0 else None
        qR0 = qexp(torch.randn(B, T, m_rot, r, 3, device=dev) * 0.4) if m_rot > 0 else None
        H0 = torch.randn(B, m, dk, dv, device=dev) * 0.25

        # (a) V5 Quaternion-Direct Triton CUDA Kernel (NO spin4_to_matrix!)
        q1, k1, v1, a1, g1, H01 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, g0, H0)]
        b1 = b0.clone().requires_grad_(True) if use_beta else None
        qL1 = qL0.clone().requires_grad_(True) if m_rot > 0 else None
        qR1 = qR0.clone().requires_grad_(True) if m_rot > 0 else None
        Y1, Hf1, Hp1 = flash_holonomy_quat_scan(
            q1, k1, v1, a1, b1, g1, qL1, qR1, H_init=H01, chunk_size=C, force_pytorch=False
        )
        _require_triton_result(Y1)
        wY, wHf, wHp = torch.randn_like(Y1), torch.randn_like(Hf1), torch.randn_like(Hp1)
        ((Y1 * wY).sum() + (Hf1 * wHf).sum() + (Hp1 * wHp).sum()).backward()

        # (b) Exact PyTorch Reference via spin4_to_matrix -> flash_holonomy_scan(force_pytorch=True)
        q2, k2, v2, a2, g2, H02 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, g0, H0)]
        b2 = b0.clone().requires_grad_(True) if use_beta else None
        qL2 = qL0.clone().requires_grad_(True) if m_rot > 0 else None
        qR2 = qR0.clone().requires_grad_(True) if m_rot > 0 else None
        R2 = spin4_to_matrix(qL2, qR2) if m_rot > 0 else None
        Y2, Hf2, Hp2 = flash_holonomy_scan(
            q2, k2, v2, a2, b2, g2, R2, H_init=H02, chunk_size=C, force_pytorch=True
        )
        ((Y2 * wY).sum() + (Hf2 * wHf).sum() + (Hp2 * wHp).sum()).backward()

        errs = {
            "fwd": (Y1 - Y2).abs().max().item(),
            "hf": (Hf1 - Hf2).abs().max().item(),
            "hp": (Hp1 - Hp2).abs().max().item(),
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
            errs["dqL"] = (qL1.grad - qL2.grad).abs().max().item()
            errs["dqR"] = (qR1.grad - qR2.grad).abs().max().item()
        worst = max(errs.values())
        assert worst < 5e-3, f"Triton V5 Quat-Direct vs PyTorch mismatch ({mode_tag}): {errs}"
        print(f"[PASS] Triton V5 Quat-Direct ({mode_tag:10s}) exact match vs PyTorch: worst_err={worst:.2e}")

    # 1b. Verify V6.1 Triton Dual-Key DeltaNet kernel vs exact PyTorch reference!
    q0 = F.normalize(torch.randn(B, T, m, dk, device=dev), dim=-1)
    ke0 = F.normalize(torch.randn(B, T, m, dk, device=dev), dim=-1)
    kw0 = F.normalize(torch.randn(B, T, m, dk, device=dev), dim=-1)
    v0 = torch.randn(B, T, m, dv, device=dev) * 0.4
    a0 = torch.sigmoid(torch.randn(B, T, m, device=dev) + 1.5)
    b0 = 2.0 * torch.sigmoid(torch.randn(B, T, m, device=dev))
    g0 = torch.sigmoid(torch.randn(B, T, m, device=dev))
    H0 = torch.randn(B, m, dk, dv, device=dev) * 0.25
    q1, ke1, kw1, v1, a1, b1, g1, H01 = [t.clone().requires_grad_(True) for t in (q0, ke0, kw0, v0, a0, b0, g0, H0)]
    Y1, Hf1, Hp1 = flash_dual_key_scan(q1, ke1, kw1, v1, a1, b1, g1, H_init=H01, chunk_size=C, force_pytorch=False)
    _require_triton_result(Y1)
    wY, wHf, wHp = torch.randn_like(Y1), torch.randn_like(Hf1), torch.randn_like(Hp1)
    ((Y1 * wY).sum() + (Hf1 * wHf).sum() + (Hp1 * wHp).sum()).backward()
    q2, ke2, kw2, v2, a2, b2, g2, H02 = [t.clone().requires_grad_(True) for t in (q0, ke0, kw0, v0, a0, b0, g0, H0)]
    Y2, Hf2, Hp2 = flash_dual_key_scan(q2, ke2, kw2, v2, a2, b2, g2, H_init=H02, chunk_size=C, force_pytorch=True)
    ((Y2 * wY).sum() + (Hf2 * wHf).sum() + (Hp2 * wHp).sum()).backward()
    dk_err = max(
        (Y1 - Y2).abs().max().item(), (Hf1 - Hf2).abs().max().item(), (Hp1 - Hp2).abs().max().item(),
        (q1.grad - q2.grad).abs().max().item(), (ke1.grad - ke2.grad).abs().max().item(),
        (kw1.grad - kw2.grad).abs().max().item(), (v1.grad - v2.grad).abs().max().item(),
        (a1.grad - a2.grad).abs().max().item(), (b1.grad - b2.grad).abs().max().item(),
        (g1.grad - g2.grad).abs().max().item(), (H01.grad - H02.grad).abs().max().item(),
    )
    assert dk_err < 5e-3, f"Triton V6.1 Dual-Key mismatch: {dk_err}"
    print(f"[PASS] Triton V6.1 Dual-Key (ablate_dual_key) exact match vs PyTorch: worst_err={dk_err:.2e}")

    # Verify V6.2 Fused Triton Quaternion Prefix Product Scan (Forward + Exact S^3 Adjoint Backward!)
    pref_worst = 0.0
    for use_init in (False, True):
        B_p, T_p, N_p = 3, 53, 13
        qp0 = torch.randn(B_p, T_p, N_p, 4, device=dev) * 1.2 + 0.25
        qip0 = (torch.randn(B_p, N_p, 4, device=dev) * 1.1 + 0.2) if use_init else None
        wQp = torch.randn(B_p, T_p, N_p, 4, device=dev)

        qp_tr = qp0.clone().requires_grad_(True)
        qip_tr = qip0.clone().requires_grad_(True) if use_init else None
        Qp_tr = flash_quaternion_prefix_product(qp_tr, qip_tr, force_pytorch=False)
        _require_triton_result(Qp_tr)
        (Qp_tr * wQp).sum().backward()

        qp_ref = qp0.clone().requires_grad_(True)
        qip_ref = qip0.clone().requires_grad_(True) if use_init else None
        Qp_ref = quaternion_prefix_product(qp_ref, qip_ref)
        (Qp_ref * wQp).sum().backward()

        err_p = max((Qp_tr - Qp_ref).abs().max().item(), (qp_tr.grad - qp_ref.grad).abs().max().item())
        if use_init:
            err_p = max(err_p, (qip_tr.grad - qip_ref.grad).abs().max().item())
        pref_worst = max(pref_worst, err_p)
        assert err_p < 5e-4, f"Triton V6.2 QuatPrefix mismatch (use_init={use_init}): {err_p}"
    print(f"[PASS] Triton V6.2 QuatPrefix Scan (fwd+bwd, odd N=13, init=F/T) exact vs Hillis-Steele: worst_err={pref_worst:.2e}")

    # Benchmark V6.2 Fused Triton Prefix Scan Pair vs PyTorch Hillis-Steele at real training shape (B=16, T=1024, N=24)!
    qL_b = F.normalize(torch.randn(16, 1024, 24, 4, device=dev), dim=-1).requires_grad_(True)
    qR_b = F.normalize(torch.randn(16, 1024, 24, 4, device=dev), dim=-1).requires_grad_(True)

    def _time_p(fn, n_warm=3, n_rep=10) -> float:
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(n_rep):
            fn()
        torch.cuda.synchronize(dev)
        return (time.perf_counter() - t0) / float(n_rep) * 1000.0

    def _run_hs():
        QL = quaternion_prefix_product(qL_b)
        QR = quaternion_prefix_product(qR_b)
        (QL.sum() + QR.sum()).backward()

    def _run_tr_pref():
        QL, QR = flash_quaternion_prefix_product_pair(qL_b, qR_b)
        (QL.sum() + QR.sum()).backward()

    ms_hs = _time_p(_run_hs)
    ms_trp = _time_p(_run_tr_pref)
    print(
        f"[BENCH V6.2 QuatPrefix B=16 T=1024 N=24] "
        f"PyTorch Hillis-Steele={ms_hs:.2f}ms | Triton-Fused={ms_trp:.2f}ms ({ms_hs / max(ms_trp, 1e-6):.1f}x speedup!)"
    )

    # Verify V7-Continuous Fused Triton Closed-Loop Spin(4) Scan (Forward + Exact Reverse-Adjoint Backward!)
    test_v7_triton_zero_generator()
    test_v7_triton_long_adjoint()
    print("[PASS] Triton V7 T=1024 outputs, gradients and adjoint trace vs PyTorch")
    cl_worst = 0.0
    for use_init in (False, True):
        B_c, T_c, N_c = 3, 47, 13
        gen0 = torch.randn(B_c, T_c, N_c, 6, device=dev) * 0.45
        u0 = F.normalize(torch.randn(B_c, T_c, N_c, 4, device=dev), dim=-1)
        p0 = F.normalize(torch.randn(B_c, T_c, N_c, 4, device=dev), dim=-1)
        gfb0 = torch.randn(B_c, T_c, N_c, device=dev) * 0.4
        cLi0 = (torch.randn(B_c, N_c, 4, device=dev) * 0.9 + 0.2) if use_init else None
        cRi0 = (torch.randn(B_c, N_c, 4, device=dev) * 0.9 + 0.2) if use_init else None
        wqL, wqR = torch.randn(B_c, T_c, N_c, 4, device=dev), torch.randn(B_c, T_c, N_c, 4, device=dev)
        wCL, wCR = torch.randn(B_c, T_c, N_c, 4, device=dev), torch.randn(B_c, T_c, N_c, 4, device=dev)

        gen1 = gen0.clone().requires_grad_(True)
        u1 = u0.clone().requires_grad_(True)
        p1 = p0.clone().requires_grad_(True)
        gfb1 = gfb0.clone().requires_grad_(True)
        cLi1 = cLi0.clone().requires_grad_(True) if use_init else None
        cRi1 = cRi0.clone().requires_grad_(True) if use_init else None
        qL1, qR1, CL1, CR1 = flash_closed_loop_spin4_scan(gen1, u1, p1, gfb1, cLi1, cRi1, force_pytorch=False)
        _require_triton_result(qL1)
        ((qL1 * wqL).sum() + (qR1 * wqR).sum() + (CL1 * wCL).sum() + (CR1 * wCR).sum()).backward()

        gen2 = gen0.clone().requires_grad_(True)
        u2 = u0.clone().requires_grad_(True)
        p2 = p0.clone().requires_grad_(True)
        gfb2 = gfb0.clone().requires_grad_(True)
        cLi2 = cLi0.clone().requires_grad_(True) if use_init else None
        cRi2 = cRi0.clone().requires_grad_(True) if use_init else None
        qL2, qR2, CL2, CR2 = flash_closed_loop_spin4_scan(gen2, u2, p2, gfb2, cLi2, cRi2, force_pytorch=True)
        ((qL2 * wqL).sum() + (qR2 * wqR).sum() + (CL2 * wCL).sum() + (CR2 * wCR).sum()).backward()

        pairs = [
            (qL1, qL2), (qR1, qR2), (CL1, CL2), (CR1, CR2),
            (gen1.grad, gen2.grad), (u1.grad, u2.grad), (p1.grad, p2.grad), (gfb1.grad, gfb2.grad),
        ]
        if use_init:
            pairs.extend([(cLi1.grad, cLi2.grad), (cRi1.grad, cRi2.grad)])
        for a, b in pairs:
            torch.testing.assert_close(a, b, atol=1e-3, rtol=1e-3)
            rel = ((a - b).abs() / b.abs().clamp_min(1.0)).max().item()
            cl_worst = max(cl_worst, rel)
    print(f"[PASS] Triton V7 Closed-Loop Spin(4) Scan (fwd+bwd, odd N=13, init=F/T) exact vs PyTorch: worst_rel_err={cl_worst:.2e}")

    gen_b = (torch.randn(16, 1024, 24, 6, device=dev) * 0.3).requires_grad_(True)
    u_b = F.normalize(torch.randn(16, 1024, 24, 4, device=dev), dim=-1).requires_grad_(True)
    p_b = F.normalize(torch.randn(16, 1024, 24, 4, device=dev), dim=-1).requires_grad_(True)
    gfb_b = (torch.randn(16, 1024, 24, device=dev) * 0.1).requires_grad_(True)

    def _run_tr_cl():
        qL_c, qR_c, CL_c, CR_c = flash_closed_loop_spin4_scan(gen_b, u_b, p_b, gfb_b, force_pytorch=False)
        (qL_c.sum() + qR_c.sum() + CL_c.sum() + CR_c.sum()).backward()

    ms_trcl = _time_p(_run_tr_cl)
    print(
        f"[BENCH V7 Closed-Loop B=16 T=1024 N=24] "
        f"Triton-Fused={ms_trcl:.2f}ms (vs Open-Loop QuatPrefix={ms_trp:.2f}ms)"
    )

    # ------------------------------------------------------------------
    # 2. GPU End-to-End Speedup Benchmark (incl. spin4_to_matrix overhead!)
    #    V5 Quat-Direct vs V3.5 Matrix vs DeltaNet vs PyTorch
    # ------------------------------------------------------------------
    for tag, B, T, m, dk, dv in (("small", 4, 1024, 12, 16, 48), ("base", 4, 1024, 16, 16, 48)):
        q = F.normalize(torch.randn(B, T, m, dk, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(B, T, m, dk, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
        v = torch.randn(B, T, m, dv, device=dev, dtype=torch.bfloat16, requires_grad=True)
        a = torch.sigmoid(torch.randn(B, T, m, device=dev, dtype=torch.bfloat16)).requires_grad_(True)
        b = (2.0 * torch.sigmoid(torch.randn(B, T, m, device=dev, dtype=torch.bfloat16))).requires_grad_(True)
        g = torch.sigmoid(torch.randn(B, T, m, device=dev, dtype=torch.bfloat16)).requires_grad_(True)
        gL_dual = (torch.randn(B, T, m // 2, 4, 3, device=dev) * 0.3).requires_grad_(True)
        gR_dual = (torch.randn(B, T, m // 2, 4, 3, device=dev) * 0.3).requires_grad_(True)

        def _time(fn, n_warm=3, n_rep=10) -> float:
            for _ in range(n_warm):
                fn()
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(n_rep):
                fn()
            torch.cuda.synchronize(dev)
            return (time.perf_counter() - t0) / float(n_rep) * 1000.0

        def _run_delta():
            y, _, _ = flash_holonomy_quat_scan(q, k, v, a, b, g, None, None, chunk_size=32, force_pytorch=False)
            y.sum().backward()

        def _run_v35_mat():
            qL = qexp(gL_dual)
            qR = qexp(gR_dual)
            R = spin4_to_matrix(qL, qR).to(torch.bfloat16)
            y, _, _ = flash_holonomy_scan(q, k, v, a, b, g, R, chunk_size=32, force_pytorch=False)
            y.sum().backward()

        def _run_v5_quat():
            qL = qexp(gL_dual).to(torch.bfloat16)
            qR = qexp(gR_dual).to(torch.bfloat16)
            y, _, _ = flash_holonomy_quat_scan(q, k, v, a, b, g, qL, qR, chunk_size=32, force_pytorch=False)
            y.sum().backward()

        ms_delta = _time(_run_delta)
        ms_v35 = _time(_run_v35_mat)
        ms_v5 = _time(_run_v5_quat)
        print(
            f"[BENCH {tag:5s} B={B} T={T} m={m}] "
            f"DeltaNet={ms_delta:.2f}ms | V3.5-Matrix(incl. spin4)={ms_v35:.2f}ms | "
            f"V5-QuatDirect={ms_v5:.2f}ms ({ms_v35/ms_v5:.2f}x faster vs V3.5, {ms_v5/ms_delta:.2f}x of DeltaNet!)"
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--v7-long-only"]:
        test_v7_triton_long_adjoint()
        print("[PASS] V7-C T=1024 forward, exact reverse sweep and carry trace")
    else:
        main()

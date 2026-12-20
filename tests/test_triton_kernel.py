"""GPU Server Self-Check (V3): Verify Unrolled 4x4 + Dual-Fiber Triton Flash-Holonomy Kernels
vs Exact PyTorch Reference and benchmark real CUDA forward+backward speedup!

Safely skips on CPU-only dev machines; automatically runs in Stage 0 of `scripts/launch_ddp.sh` on GPU servers.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from holonomy_lm.lie_ops import qexp, spin4_to_matrix
from holonomy_lm.triton_gauge_kernel import flash_holonomy_scan, is_triton_enabled


def main() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] No CUDA GPU detected locally — Triton V3 kernel will auto-verify on GPU server.")
        return

    dev = torch.device("cuda:0")
    if not is_triton_enabled(torch.empty(1, device=dev), dk=16):
        print("[SKIP] Triton not installed or HOLONOMY_NO_TRITON=1; using exact PyTorch factored engine.")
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
    for mode_tag, use_beta, m_rot in modes:
        q0 = F.normalize(torch.randn(B, T, m, dk, device=dev), dim=-1)
        k0 = F.normalize(torch.randn(B, T, m, dk, device=dev), dim=-1)
        v0 = torch.randn(B, T, m, dv, device=dev) * 0.4
        a0 = torch.sigmoid(torch.randn(B, T, m, device=dev) + 1.5)
        b0 = (2.0 * torch.sigmoid(torch.randn(B, T, m, device=dev))) if use_beta else None
        g0 = torch.sigmoid(torch.randn(B, T, m, device=dev))
        R0 = (
            spin4_to_matrix(
                qexp(torch.randn(B, T, m_rot, r, 3, device=dev) * 0.4),
                qexp(torch.randn(B, T, m_rot, r, 3, device=dev) * 0.4),
            )
            if m_rot > 0
            else None
        )
        H0 = torch.randn(B, m, dk, dv, device=dev) * 0.25

        # 1. Triton V3
        q1, k1, v1, a1, g1, H01 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, g0, H0)]
        b1 = b0.clone().requires_grad_(True) if use_beta else None
        R1 = R0.clone().requires_grad_(True) if m_rot > 0 else None
        Y1, Hf1, Hp1 = flash_holonomy_scan(q1, k1, v1, a1, b1, g1, R1, H_init=H01, chunk_size=C, force_pytorch=False)
        wY, wHf, wHp = torch.randn_like(Y1), torch.randn_like(Hf1), torch.randn_like(Hp1)
        ((Y1 * wY).sum() + (Hf1 * wHf).sum() + (Hp1 * wHp).sum()).backward()

        # 2. Exact PyTorch Reference
        q2, k2, v2, a2, g2, H02 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, g0, H0)]
        b2 = b0.clone().requires_grad_(True) if use_beta else None
        R2 = R0.clone().requires_grad_(True) if m_rot > 0 else None
        Y2, Hf2, Hp2 = flash_holonomy_scan(q2, k2, v2, a2, b2, g2, R2, H_init=H02, chunk_size=C, force_pytorch=True)
        ((Y2 * wY).sum() + (Hf2 * wHf).sum() + (Hp2 * wHp).sum()).backward()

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
        assert worst < 5e-3, f"Triton V3 vs PyTorch mismatch ({mode_tag}): {errs}"
        print(f"[PASS] Triton V3 CUDA kernel ({mode_tag:10s}) exact match vs PyTorch: worst_err={worst:.2e}")

    # GPU speedup benchmark at B=4, T=1024, m=12, dk=16, dv=48 (small preset!)
    B, T, m, dk, dv = 4, 1024, 12, 16, 48
    q = F.normalize(torch.randn(B, T, m, dk, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(B, T, m, dk, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    v = torch.randn(B, T, m, dv, device=dev, dtype=torch.bfloat16, requires_grad=True)
    a = torch.sigmoid(torch.randn(B, T, m, device=dev, dtype=torch.bfloat16)).requires_grad_(True)
    b = (2.0 * torch.sigmoid(torch.randn(B, T, m, device=dev, dtype=torch.bfloat16))).requires_grad_(True)
    g = torch.sigmoid(torch.randn(B, T, m, device=dev, dtype=torch.bfloat16)).requires_grad_(True)
    R_full = spin4_to_matrix(
        qexp(torch.randn(B, T, m, 4, 3, device=dev) * 0.3),
        qexp(torch.randn(B, T, m, 4, 3, device=dev) * 0.3),
    ).to(torch.bfloat16).requires_grad_(True)
    R_dual = R_full[:, :, m // 2 :].detach().clone().requires_grad_(True)

    def _bench(R_arg, force_py: bool) -> float:
        for _ in range(3):
            y, _, _ = flash_holonomy_scan(q, k, v, a, b, g, R_arg, chunk_size=32, force_pytorch=force_py)
            y.sum().backward()
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(10):
            y, _, _ = flash_holonomy_scan(q, k, v, a, b, g, R_arg, chunk_size=32, force_pytorch=force_py)
            y.sum().backward()
        torch.cuda.synchronize(dev)
        return (time.perf_counter() - t0) / 10.0 * 1000.0

    ms_delta = _bench(None, force_py=False)
    ms_dual = _bench(R_dual, force_py=False)
    ms_full = _bench(R_full, force_py=False)
    ms_py = _bench(R_dual, force_py=True)
    print(
        f"[BENCH] V3 Unrolled-4x4 (B=4, T=1024, m=12, dk=16, dv=48): "
        f"DeltaNet={ms_delta:.2f}ms | Dual-Fiber={ms_dual:.2f}ms | Full-O16={ms_full:.2f}ms | PyTorch={ms_py:.2f}ms "
        f"({ms_py/ms_dual:.1f}x speedup!)"
    )


if __name__ == "__main__":
    main()

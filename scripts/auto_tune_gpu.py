"""Real-time Shared-GPU VRAM Prober & Hyperparameter Auto-Tuner for N-GPU DDP.

Inspects actual free VRAM across ALL visible GPUs (accounting for co-resident users),
reserves a polite safety buffer, runs live forward+backward+AdamW probes on the most
constrained GPU to find the largest safe per-GPU micro-batch size and sequence length,
and computes exact `grad_accum` to preserve the target global token batch size!

Usage (prints shell exports to stdout, diagnostics to stderr):
    eval "$(python scripts/auto_tune_gpu.py --preset small --seq-len 1024 --bf16)"
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from holonomy_lm.models import build_model


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def probe_peak_vram_mb(
    arch: str,
    preset: str,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    use_bf16: bool,
    grad_checkpoint: bool,
) -> float | None:
    """Run 1 real forward + backward + AdamW step and return peak allocated VRAM (MB), or None on OOM."""
    model = opt = x = out = None
    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        model = build_model(arch, preset=preset, vocab_size=vocab_size, use_checkpoint=grad_checkpoint).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
        x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

        amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_bf16):
            out = model(x, labels=x, wilson_weight=0.01, ponder_weight=0.05)
        out["loss"].backward()
        opt.step()
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        return float(peak_mb)
    except RuntimeError as err:
        if "out of memory" in str(err).lower():
            return None
        raise
    finally:
        model = opt = x = out = None
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description="Shared-GPU Real-Time VRAM Prober & Auto-Tuner")
    p.add_argument("--arch", type=str, default="holonomy_full", help="Heaviest model arch to probe")
    p.add_argument("--preset", type=str, default="small", choices=["nano", "tiny", "small", "base", "medium"])
    p.add_argument("--vocab-size", type=int, default=50304)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--sft-max-len", type=int, default=1024)
    p.add_argument("--target-global-tokens", type=int, default=65536)
    p.add_argument("--sft-target-bs", type=int, default=32)
    p.add_argument("--reserve-mb", type=int, default=2500, help="Polite safety headroom (MB) for shared GPUs")
    p.add_argument("--reserve-frac", type=float, default=0.18, help="Also reserve >=18% of free VRAM for teammates")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--no-grad-checkpoint", action="store_true")
    args = p.parse_args()

    if not torch.cuda.is_available():
        _log("[AutoTune] No CUDA GPU detected; emitting safe CPU fallback params.")
        print("BASE_BS=2")
        print("BASE_ACCUM=1")
        print(f"SEQ_LEN={min(args.seq_len, 128)}")
        print("SFT_BS=2")
        print("SFT_ACCUM=1")
        print(f"SFT_MAX_LEN={min(args.sft_max_len, 128)}")
        print("USE_GRAD_CKPT=0")
        return

    n_gpus = torch.cuda.device_count()
    free_list = []
    _log(f"[AutoTune] Scanning {n_gpus} visible GPU(s) for shared-card free VRAM...")
    for i in range(n_gpus):
        free_b, total_b = torch.cuda.mem_get_info(i)
        free_mb = free_b / (1024 ** 2)
        total_mb = total_b / (1024 ** 2)
        name = torch.cuda.get_device_name(i)
        _log(f"  GPU {i} ({name}): free = {free_mb:7.0f} MB / total = {total_mb:7.0f} MB")
        free_list.append((free_mb, i))

    min_free_mb, bottleneck_idx = min(free_list, key=lambda t: t[0])
    reserve = max(float(args.reserve_mb), min_free_mb * args.reserve_frac)
    budget_mb = min_free_mb - reserve
    # Account for ~15% extra DDP NCCL communication/bucket overhead during multi-GPU training
    ddp_overhead = 1.15 if n_gpus > 1 else 1.05
    probe_limit_mb = budget_mb / ddp_overhead

    _log(
        f"[AutoTune] Bottleneck GPU={bottleneck_idx} (free={min_free_mb:.0f} MB) | "
        f"shared-card reserve={reserve:.0f} MB -> usable budget={budget_mb:.0f} MB "
        f"(probe ceiling={probe_limit_mb:.0f} MB incl. DDP overhead)"
    )

    if probe_limit_mb < 1500:
        _log(
            f"[AutoTune] ERROR: Bottleneck GPU {bottleneck_idx} has only {min_free_mb:.0f} MB free "
            f"(usable {probe_limit_mb:.0f} MB < 1500 MB). Exclude busy card(s) from CUDA_VISIBLE_DEVICES!"
        )
        sys.exit(2)

    device = torch.device(f"cuda:{bottleneck_idx}")
    torch.cuda.set_device(device)
    use_ckpt = not args.no_grad_checkpoint

    # Probe Base (seq_len candidates descending if tight on shared VRAM)
    seq_candidates = [args.seq_len]
    if args.seq_len > 512:
        seq_candidates.append(512)
    if args.seq_len > 256:
        seq_candidates.append(256)

    bs_candidates = [16, 8, 4, 2, 1]
    chosen_seq = None
    chosen_bs = None
    chosen_peak = None

    for seq_try in seq_candidates:
        for bs_try in bs_candidates:
            peak = probe_peak_vram_mb(
                arch=args.arch,
                preset=args.preset,
                vocab_size=args.vocab_size,
                batch_size=bs_try,
                seq_len=seq_try,
                device=device,
                use_bf16=args.bf16,
                grad_checkpoint=use_ckpt,
            )
            if peak is not None and peak <= probe_limit_mb:
                chosen_seq = seq_try
                chosen_bs = bs_try
                chosen_peak = peak
                _log(f"  [Probe BASE PASS] seq={seq_try}, micro_bs={bs_try} -> peak={peak:.0f} MB <= {probe_limit_mb:.0f} MB")
                break
            else:
                status = "OOM" if peak is None else f"{peak:.0f} MB > {probe_limit_mb:.0f} MB"
                _log(f"  [Probe BASE skip] seq={seq_try}, micro_bs={bs_try} -> {status}")
        if chosen_bs is not None:
            break

    if chosen_bs is None or chosen_seq is None:
        _log(
            f"[AutoTune] ERROR: Preset '{args.preset}' does not fit in {probe_limit_mb:.0f} MB usable VRAM. "
            f"Try smaller PRESET=tiny/small or choose freer GPUs in CUDA_VISIBLE_DEVICES."
        )
        sys.exit(2)

    base_accum = max(1, math.ceil(args.target_global_tokens / (n_gpus * chosen_bs * chosen_seq)))
    eff_toks = n_gpus * chosen_bs * base_accum * chosen_seq

    # SFT uses same or slightly smaller safe micro-batch & seq_len
    sft_max_len = min(args.sft_max_len, chosen_seq)
    sft_bs = max(1, min(chosen_bs, 4))
    sft_accum = max(1, math.ceil(args.sft_target_bs / (n_gpus * sft_bs)))

    _log(
        f"[AutoTune] SELECTED SAFE SHARED-GPU CONFIG:\n"
        f"  BASE: SEQ_LEN={chosen_seq} | BASE_BS={chosen_bs}/gpu | BASE_ACCUM={base_accum} "
        f"| global={eff_toks:,} tok/step | est_VRAM~{chosen_peak * ddp_overhead:.0f} MB\n"
        f"  SFT : SFT_MAX_LEN={sft_max_len} | SFT_BS={sft_bs}/gpu | SFT_ACCUM={sft_accum} "
        f"| global={n_gpus * sft_bs * sft_accum} seqs/step"
    )

    # Emit clean shell variable assignments to stdout for `eval "$(...)"`
    print(f"BASE_BS={chosen_bs}")
    print(f"BASE_ACCUM={base_accum}")
    print(f"SEQ_LEN={chosen_seq}")
    print(f"SFT_BS={sft_bs}")
    print(f"SFT_ACCUM={sft_accum}")
    print(f"SFT_MAX_LEN={sft_max_len}")
    print(f"USE_GRAD_CKPT={1 if use_ckpt else 0}")


if __name__ == "__main__":
    main()

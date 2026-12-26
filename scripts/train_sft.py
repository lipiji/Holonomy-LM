"""SFT (Supervised Fine-Tuning) Script with Native 2x24GB Dual-GPU DDP & Exact Prompt Loss Masking.

Loads ANY Base checkpoint (holonomy_full, holonomy_pure, deltanet, mamba_ssm, llama_rope),
fine-tunes on real Instruction + Math (GSM8K) + Code SFT data, evaluates held-out SFT loss
and sample generations, and saves the SFT checkpoint!

2x24GB Dual-GPU DDP Example:
    torchrun --nproc_per_node=2 scripts/train_sft.py \
        --base-ckpt runs/base_holonomy_full/base_latest.pt \
        --sft-dataset sft_mix --max-seq-len 1024 --batch-size 4 --grad-accum 4 \
        --epochs 2 --lr 8e-5 --bf16 --grad-checkpoint --out-dir runs/sft_holonomy_full
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.sft_data import SFTDataset, load_sft_records, make_sft_collator
from data.tokenizer import HolonomyTokenizer
from holonomy_lm.distributed import (
    all_reduce_mean,
    barrier,
    cleanup_distributed,
    init_distributed,
    seed_everything,
    unwrap_model,
)
from holonomy_lm.models import HolonomyLM, ModelConfig


@torch.no_grad()
def evaluate_sft(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    max_batches: int = 30,
    pad_token_id: int | None = None,
) -> tuple[float, float]:
    raw = unwrap_model(model)
    raw.eval()
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32
    losses, wilsons = [], []
    for idx, (x, y) in enumerate(val_loader):
        if idx >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = raw(x, labels=y, wilson_weight=0.0, pad_token_id=pad_token_id)
        losses.append(out["ce_loss"].item())
        wilsons.append(out["wilson_loss"].item())
    return sum(losses) / max(len(losses), 1), sum(wilsons) / max(len(wilsons), 1)


def main() -> None:
    p = argparse.ArgumentParser(description="Holonomy-LM 2x24GB DDP Supervised Fine-Tuning (SFT)")
    p.add_argument("--base-ckpt", type=str, required=True, help="Path to base_latest.pt checkpoint")
    p.add_argument(
        "--sft-dataset",
        type=str,
        default="sft_mix",
        choices=["alpaca_cleaned", "gsm8k", "code_alpaca", "sft_mix", "local_jsonl", "synthetic_sft"],
    )
    p.add_argument("--sft-path", type=str, default=None)
    p.add_argument("--max-samples", type=int, default=24000)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0, help="Optional hard cap on optimizer steps (0 = full epochs)")
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--wilson-weight", type=float, default=0.01)
    p.add_argument("--ponder-weight", type=float, default=0.05)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="runs/sft_run")
    args = p.parse_args()

    ctx = init_distributed(args.device)
    seed_everything(args.seed, ctx.rank)
    out_dir = Path(args.out_dir)
    if ctx.is_master:
        out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    cfg.use_checkpoint = args.grad_checkpoint
    tok_meta = ckpt.get("tokenizer_meta", {"byte_level": False})
    tok = HolonomyTokenizer.from_meta(tok_meta)

    model = HolonomyLM(cfg).to(ctx.device)
    model.load_state_dict(ckpt["model"], strict=True)
    n_params = model.num_parameters()

    train_recs, val_recs = load_sft_records(
        args.sft_dataset, max_samples=args.max_samples, local_jsonl=args.sft_path, seed=args.seed
    )
    train_ds = SFTDataset(train_recs, tok, max_seq_len=args.max_seq_len)
    val_ds = SFTDataset(val_recs, tok, max_seq_len=args.max_seq_len)
    collate_fn = make_sft_collator(tok.special.pad_id, pad_to_multiple=16)

    sampler = DistributedSampler(train_ds, num_replicas=ctx.world_size, rank=ctx.rank, shuffle=True, seed=args.seed) if ctx.distributed else None
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        collate_fn=collate_fn, drop_last=True
    )
    val_loader = DataLoader(val_ds, batch_size=max(1, args.batch_size), shuffle=False, collate_fn=collate_fn)

    if ctx.distributed:
        model = DDP(
            model,
            device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None,
            gradient_as_bucket_view=True,
        )

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05, fused=(ctx.device.type == "cuda")
    )
    eff_grad_accum = min(args.grad_accum, max(1, len(train_loader)))
    steps_per_epoch = max(1, len(train_loader) // eff_grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else max(1, steps_per_epoch * args.epochs)
    warmup = max(2, total_steps // 15)

    def lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = (st - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    amp_enabled = args.bf16 and ctx.device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32

    if ctx.is_master:
        print(
            f"=== SFT [{cfg.arch}] from {args.base_ckpt} ===\n"
            f"  params={n_params:,} | dataset={args.sft_dataset} (train={len(train_ds)}, val={len(val_ds)})\n"
            f"  total_steps={total_steps} | world_size={ctx.world_size} | bf16={amp_enabled}"
        )

    t0 = time.perf_counter()
    global_step = 0
    model.train()
    opt.zero_grad(set_to_none=True)
    micro_idx = 0
    ce_buf = 0.0

    for ep in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(ep)
        for x, y in train_loader:
            x, y = x.to(ctx.device, non_blocking=True), y.to(ctx.device, non_blocking=True)
            is_sync_step = ((micro_idx + 1) % eff_grad_accum == 0)
            sync_ctx = model.no_sync() if (ctx.distributed and not is_sync_step) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast(device_type=ctx.device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = model(
                        x,
                        labels=y,
                        wilson_weight=args.wilson_weight,
                        ponder_weight=args.ponder_weight,
                        pad_token_id=tok.special.pad_id,
                    )
                    loss = out["loss"] / eff_grad_accum
                loss.backward()
            ce_buf += out["ce_loss"].item() / eff_grad_accum
            micro_idx += 1

            if is_sync_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                if global_step in (1, total_steps) or global_step % max(1, total_steps // 10) == 0:
                    g_ce = all_reduce_mean(ce_buf, ctx)
                    if ctx.is_master:
                        print(f"  [SFT] step {global_step:4d}/{total_steps} | loss={g_ce:.4f} | lr={sched.get_last_lr()[0]:.2e}")
                ce_buf = 0.0

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    barrier(ctx)
    if ctx.is_master:
        val_loss, val_wilson = evaluate_sft(
            model, val_loader, ctx.device, amp_enabled, pad_token_id=tok.special.pad_id
        )
        raw = unwrap_model(model)
        # Quick sample generation preview
        sample_prompt = val_recs[0]["instruction"] if val_recs else "Solve step by step: What is 3 + 4 * 2?"
        p_ids = torch.tensor([tok.format_sft_prompt(sample_prompt)], device=ctx.device)
        gen_ids = raw.generate(p_ids, max_new_tokens=64, temperature=0.0, eos_token_id=tok.special.eos_id)
        gen_text = tok.decode(gen_ids[0, p_ids.shape[1]:].tolist())

        print(f"  [SFT VAL] ce_loss={val_loss:.4f} (ppl={math.exp(min(val_loss,20)):.2f}) | wilson={val_wilson:.4f}")
        print(f"  [SAMPLE] Q: {sample_prompt[:80]}...\n           A: {gen_text[:160]}")

        ckpt_path = out_dir / "sft_latest.pt"
        torch.save(
            {
                "stage": "sft",
                "base_ckpt": args.base_ckpt,
                "step": global_step,
                "model": raw.state_dict(),
                "config": raw.cfg.to_dict(),
                "tokenizer_meta": tok_meta,
                "val_loss": round(val_loss, 4),
            },
            ckpt_path,
        )
        summary = {
            "stage": "sft",
            "arch": cfg.arch,
            "params": n_params,
            "sft_dataset": args.sft_dataset,
            "steps": global_step,
            "val_ce_loss": round(val_loss, 4),
            "val_ppl": round(math.exp(min(val_loss, 20)), 3),
            "val_wilson_curvature": round(val_wilson, 5),
            "train_time_s": round(time.perf_counter() - t0, 2),
            "sample_prompt": sample_prompt[:120],
            "sample_response": gen_text[:200],
        }
        (out_dir / "sft_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Synchronize all ranks BEFORE destroying NCCL process group so non-master ranks don't tear down early!
    barrier(ctx)
    cleanup_distributed(ctx)


if __name__ == "__main__":
    main()

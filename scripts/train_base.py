"""Base Pretraining Script with Native 2x24GB Dual-GPU DDP, BF16 AMP, Wilson Curvature Aux Loss,
and OOD Context-Length Perplexity Evaluation.

Single-GPU / CPU:
    python scripts/train_base.py --arch holonomy_full --preset nano --data-dir data_cache/synthetic --steps 30

2x24GB Dual-GPU DDP (RTX 3090 / 4090):
    torchrun --nproc_per_node=2 scripts/train_base.py \
        --arch holonomy_full --preset base --data-dir data_cache/general_code_mix_tiktoken-gpt2 \
        --seq-len 1024 --batch-size 8 --grad-accum 4 --steps 10000 --lr 4e-4 \
        --bf16 --grad-checkpoint --out-dir runs/base_holonomy_full
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.pretrain_data import LMEvalStats, MemmapLMDataset, _sha256_file, prepare_pretrain_shards
from data.tokenizer import HolonomyTokenizer
from holonomy_lm.distributed import (
    all_reduce_mean,
    barrier,
    cleanup_distributed,
    init_distributed,
    seed_everything,
    unwrap_model,
)
from holonomy_lm.models import ALL_ARCHS, V7_ARCHS, build_model, get_preset_config
from holonomy_lm.triton_gauge_kernel import is_triton_enabled


def build_optimizer(
    model: nn.Module, lr: float, weight_decay: float, device: torch.device,
    *, v7_lr_scope: str = "none", v7_lr_scale: float = 0.1,
) -> torch.optim.Optimizer:
    """Split the original decay groups by projection while retaining their LR ratios under LambdaLR."""
    projections = {
        "none": (),
        "gamma": ("cl_gamma_proj",),
        "feedback": ("cl_gamma_proj", "cl_u_proj", "cl_p_proj"),
    }
    if v7_lr_scope not in projections:
        raise ValueError(f"Unknown V7 learning-rate scope: {v7_lr_scope}")
    if not math.isfinite(v7_lr_scale) or v7_lr_scale <= 0:
        raise ValueError("V7 learning-rate scale must be positive and finite")
    selected = projections[v7_lr_scope]
    decay, no_decay = [], []
    slow_decay, slow_no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # Match the direct owner, independent of a DDP or compile wrapper prefix.
        slow = name.rpartition(".")[0].rpartition(".")[2] in selected
        if (
            p.ndim < 2
            or "norm" in name
            or "bias" in name
            or "log_" in name
            or "step_scale" in name
            or "step_logit" in name
            or "fb_weight" in name
            or "curv_weight" in name
            or "anchor_scale" in name
            or "s_init" in name
            or "mix_state" in name
            or "mix_in" in name
        ):
            (slow_no_decay if slow else no_decay).append(p)
        else:
            (slow_decay if slow else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    if selected:
        if not (slow_decay or slow_no_decay):
            raise ValueError(f"No trainable V7 projections for scope {v7_lr_scope!r}")
        # Leave the two-group layout untouched for legacy checkpoints.
        groups[0]["name"] = "base_decay"
        groups[1]["name"] = "base_no_decay"
        groups.extend([
            {"name": f"{v7_lr_scope}_decay", "params": slow_decay,
             "weight_decay": weight_decay, "lr": lr * v7_lr_scale},
            {"name": f"{v7_lr_scope}_no_decay", "params": slow_no_decay,
             "weight_decay": 0.0, "lr": lr * v7_lr_scale},
        ])
    use_fused = device.type == "cuda"
    return torch.optim.AdamW(
        groups,
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=use_fused,
    )


@torch.no_grad()
def evaluate_val_ppls(
    model: nn.Module,
    val_bin: Path,
    eval_lengths: list[int],
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    eval_batches: int = 8,
) -> tuple[dict[int, float], float]:
    raw = unwrap_model(model)
    raw.eval()
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32
    ppls: dict[int, float] = {}
    mean_wilson = 0.0
    wilson_cnt = 0

    for L in eval_lengths:
        ds = MemmapLMDataset(val_bin, seq_len=L, stride=L)
        if len(ds) < 1:
            continue
        loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=False, drop_last=False)
        stats = LMEvalStats()
        for idx, (x, y) in enumerate(loader):
            if idx >= eval_batches:
                break
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = raw(x, labels=y, wilson_weight=0.0)
            stats.add(out["ce_loss"].item(), y)
            mean_wilson += out["wilson_loss"].item()
            wilson_cnt += 1
        if stats.targets:
            ppls[L] = stats.perplexity()

    return ppls, (mean_wilson / max(wilson_cnt, 1))


def training_loader(dataset, ctx, batch_size: int, seed: int) -> DataLoader:
    # Epoch-indexed shuffle on one GPU as well as DDP. Model initialization
    # and validation must never advance the training data RNG.
    sampler = DistributedSampler(dataset, num_replicas=ctx.world_size, rank=ctx.rank, shuffle=True, seed=seed)
    on_cuda = ctx.device.type == "cuda"
    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, drop_last=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=2 if on_cuda else 0, pin_memory=on_cuda, persistent_workers=on_cuda,
    )


def training_batches(loader, consumed: int):
    """Resume at the next microbatch, including across epoch boundaries."""
    if not len(loader):
        raise ValueError("Training shard has no full batch for this world size and sequence length")
    epoch, offset = divmod(consumed, len(loader))
    while True:
        loader.sampler.set_epoch(epoch)
        batches = iter(loader)
        for _ in range(offset):
            next(batches)
        yield from batches
        epoch += 1
        offset = 0


def main() -> None:
    p = argparse.ArgumentParser(description="Holonomy-LM 2x24GB DDP Base Pretraining")
    p.add_argument(
        "--arch",
        type=str,
        default="holonomy_full",
        choices=list(ALL_ARCHS),
    )
    p.add_argument("--preset", type=str, default="small", choices=["nano", "tiny", "small", "base", "medium"])
    p.add_argument("--data-dir", type=str, default=None, help="Directory containing train.bin, val.bin, meta.json")
    p.add_argument("--dataset", type=str, default="synthetic", help="Auto-prepare dataset if --data-dir missing")
    p.add_argument("--hf-tokenizer", type=str, default=None)
    p.add_argument("--byte-level", action="store_true")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-lengths", nargs="+", type=int, default=[512, 1024, 2048])
    p.add_argument("--batch-size", type=int, default=8, help="Per-GPU micro batch size")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--stop-at-step", type=int, help="Absolute cutoff; --steps still controls the LR schedule")
    p.add_argument("--diag-v7-every", type=int, default=0, help="Check every update, report geometry every N steps")
    p.add_argument("--diag-replay", type=Path, help="Replay one saved V7 diagnostic step with the original ranks")
    p.add_argument("--v7-lr-scope", choices=["none", "gamma", "feedback"], default="none",
                   help="Phase 2A: reduce only the gamma projection LR or all three feedback projection LRs")
    p.add_argument("--v7-lr-scale", type=float, default=0.1)
    p.add_argument("--v7-save-steps", type=int, nargs="+", help="Phase 2C: save pre-update replay bundles")
    p.add_argument("--v7-mask", default="clean", help="Replay only: disable feedback on layer:block pairs")
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--wilson-weight", type=float, default=0.01)
    p.add_argument("--ponder-weight", type=float, default=0.05)
    p.add_argument("--think-steps", type=int, default=None, help="Override System-2 Equilibrium thinking steps")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--run-id", help="Fingerprint of the V7 suite command, code and data")
    p.add_argument("--out-dir", type=str, default="runs/base_run")
    args = p.parse_args()
    if min(args.steps, args.eval_every, args.grad_accum, args.batch_size) < 1:
        p.error("steps, eval-every, grad-accum and batch-size must be positive")

    if args.stop_at_step is not None and not 1 <= args.stop_at_step <= args.steps:
        p.error("stop-at-step must be within the original schedule")
    if args.diag_v7_every < 0 or (args.diag_replay and (not args.diag_v7_every or args.resume)):
        p.error("replay requires positive --diag-v7-every and no --resume")
    phase2 = args.v7_lr_scope != "none"
    if phase2 and (not args.diag_v7_every or args.arch != "v7_closed_c"):
        p.error("Phase 2 requires v7_closed_c and positive --diag-v7-every")
    if args.v7_mask != "clean" and not (phase2 and args.diag_replay):
        p.error("--v7-mask can only be used in a separate Phase 2 replay")
    if args.v7_save_steps and (not phase2 or any(s < 1 or s > args.steps for s in args.v7_save_steps)):
        p.error("--v7-save-steps must be within the Phase 2 training schedule")
    if phase2 and not args.v7_save_steps:
        args.v7_save_steps = [s for s in (180, 260, 340, 360, 380) if s <= args.steps]
    if args.diag_v7_every:
        if args.arch not in ("v7_closed_c", "v7_closed_c_g0") or args.compile or args.grad_checkpoint:
            p.error("V7 diagnostics require eager closed C/C0 without checkpoint recomputation")
        if args.diag_replay:
            args.resume = str(args.diag_replay / "pre_step.pt")
        if phase2 and args.resume and not args.diag_replay and Path(args.out_dir).exists() and any(Path(args.out_dir).iterdir()):
            root = Path(args.out_dir)
            if (root / "base_latest.pt").resolve() != Path(args.resume).resolve():
                p.error("Phase 2 may append only to the directory of its own progress checkpoint")
            summary = json.loads((root / "phase2_summary.json").read_text(encoding="utf-8"))
            progress = json.loads((root / "phase2_progress.json").read_text(encoding="utf-8"))
            if summary["reason"] != "stop_at_step" or summary["step"] != progress["step"]:
                p.error("Cannot mix fresh or incomplete evidence with an existing diagnostic session")
            with (root / "updates.jsonl").open(encoding="utf-8") as stream:
                if [json.loads(row)["step"] for row in stream] != list(range(1, progress["step"] + 1)):
                    p.error("The update trace and the continuation checkpoint disagree")
        elif Path(args.out_dir).exists() and any(Path(args.out_dir).iterdir()):
            p.error("V7 diagnostics require an empty output directory")
    ctx = init_distributed(args.device)
    try:
        _train(args, ctx)
    finally:
        cleanup_distributed(ctx)


def _train(args, ctx):
    seed_everything(args.seed, ctx.rank)
    out_dir = Path(args.out_dir)
    if ctx.is_master:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve or auto-prepare data directory (rank 0 prepares, others wait at barrier)
    data_dir = Path(args.data_dir) if args.data_dir else (ROOT / "data_cache" / args.dataset)
    if args.diag_v7_every and not (data_dir / "meta.json").exists():
        raise FileNotFoundError(f"Diagnostics require existing training shards at {data_dir}")
    if ctx.is_master and not (data_dir / "meta.json").exists():
        tok = HolonomyTokenizer(byte_level=args.byte_level, hf_tokenizer=args.hf_tokenizer)
        print(f"[Rank 0] Shards not found in {data_dir}; preparing dataset='{args.dataset}' ({tok.name})...")
        prepare_pretrain_shards(args.dataset, data_dir, tok, max_tokens=20_000_000)
    barrier(ctx)

    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    vocab_size = int(meta["vocab_size"])

    train_ds = MemmapLMDataset(data_dir / "train.bin", seq_len=args.seq_len, stride=max(1, args.seq_len // 2))
    train_loader = training_loader(train_ds, ctx, args.batch_size, args.seed)

    model = build_model(
        arch=args.arch,
        preset=args.preset,
        vocab_size=vocab_size,
        use_checkpoint=args.grad_checkpoint,
        n_think_steps=args.think_steps,
    ).to(ctx.device)

    start_step, prior_seconds, history = 0, 0.0, []
    phase2 = args.v7_lr_scope != "none"
    resume_rng = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if args.diag_replay or phase2:
            keys = ("arch", "preset", "seq_len", "batch_size", "grad_accum", "steps", "seed", "lr", "bf16",
                    "weight_decay", "wilson_weight", "ponder_weight", "think_steps")
            if (ckpt.get("world_size") != ctx.world_size or ckpt["config"] != model.cfg.to_dict()
                    or ckpt["args"].get("v7_lr_scope", "none") != args.v7_lr_scope
                    or (phase2 and ckpt["args"]["v7_lr_scale"] != args.v7_lr_scale)
                    or any(getattr(args, k) != ckpt["args"][k] for k in keys)):
                raise ValueError("Replay requires matching training arguments and world size")
            if phase2 and not args.diag_replay:
                resume_rng = ckpt["rank_rng"][ctx.rank]
        if args.run_id and not args.diag_replay and (ckpt.get("run_id") != args.run_id or ckpt.get("world_size") != ctx.world_size
                            or ckpt.get("target_steps") != args.steps or "optimizer" not in ckpt):
            raise ValueError("Incompatible V7 training checkpoint")
        model.load_state_dict(ckpt["model"])
        start_step = int(ckpt.get("step", 0))
        if args.run_id and not args.diag_replay and not 0 < start_step < args.steps:
            raise ValueError("Expected an intermediate checkpoint")

    n_params = model.num_parameters()
    if ctx.distributed:
        # Wrap DDP BEFORE torch.compile (PyTorch official best practice for DDPOptimizer)
        # gradient_as_bucket_view=True avoids extra grad copy before NCCL All-Reduce!
        model = DDP(
            model,
            device_ids=[ctx.local_rank] if ctx.device.type == "cuda" else None,
            gradient_as_bucket_view=True,
        )
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, device=ctx.device,
                          v7_lr_scope=args.v7_lr_scope, v7_lr_scale=args.v7_lr_scale)
    warmup = max(5, args.steps // 20)

    def lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = (st - warmup) / max(1, args.steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if args.resume:
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
            sched.load_state_dict(ckpt["scheduler"])
            history = ckpt.get("history", [])
            prior_seconds = ckpt.get("train_time_s", 0.0)
        del ckpt
    amp_enabled = args.bf16 and ctx.device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32

    eff_tokens_per_step = args.batch_size * args.grad_accum * ctx.world_size * args.seq_len
    raw_cfg = unwrap_model(model).cfg
    v62_width = (get_preset_config("holonomy_v62", args.preset, vocab_size=vocab_size).d_ff
                 if args.arch in V7_ARCHS else None)
    triton_active = is_triton_enabled(torch.empty(1, device=ctx.device), raw_cfg.d_k)
    if ctx.is_master:
        print(
            f"=== BASE PRETRAIN [{args.arch} | {args.preset}] ===\n"
            f"  params={n_params:,} | d_k={raw_cfg.d_k} | d_v={raw_cfg.d_v} | d_ff={raw_cfg.d_ff} | dual_fiber={raw_cfg.dual_fiber} | gauge_rank={raw_cfg.gauge_rank} | triton={triton_active}\n"
            f"  mera={raw_cfg.use_mera_pyramid}{tuple(raw_cfg.mera_scales) if raw_cfg.use_mera_pyramid else ''} | "
            f"v6_core={raw_cfg.v6_variational_core} | gauge_rope={raw_cfg.use_gauge_rope} | dual_swa={raw_cfg.dual_fiber_swa} | "
            f"cl_mode={raw_cfg.closed_loop_mode}(g0={raw_cfg.closed_loop_gamma_init}) | core_idx={getattr(unwrap_model(model), 'core_indices', [])}\n"
            f"  world_size={ctx.world_size} | device={ctx.device} | bf16={amp_enabled}\n"
            f"  data={data_dir} ({meta['tokenizer']}, train_toks={meta['train_tokens']:,})\n"
            f"  seq_len={args.seq_len} | eff_tokens/step={eff_tokens_per_step:,} | wilson_w={args.wilson_weight} | ponder_w={args.ponder_weight}"
        )

    data_iter = training_batches(train_loader, start_step * args.grad_accum)
    end_step = start_step + 1 if args.diag_replay else (args.stop_at_step or args.steps)
    diag = None
    if args.diag_v7_every:
        from holonomy_lm.v7_diagnostics import V7Diagnostics
        if end_step <= start_step or end_step > args.steps:
            raise ValueError("No diagnostic steps left to run")
        diag = V7Diagnostics(args, ctx, model, opt, sched, start_step, end_step, eff_tokens_per_step)
        if resume_rng is not None:
            diag.resume(resume_rng, prior_seconds)
    t0 = time.perf_counter()
    model.train()

    for step in range(start_step + 1, end_step + 1):
        opt.zero_grad(set_to_none=True)
        if diag:
            diag.begin(step, data_iter)
        ce_accum = 0.0
        w_accum = 0.0

        for micro in range(args.grad_accum):
            x, y = diag.batches[micro] if diag else next(data_iter)

            x = x.to(ctx.device, non_blocking=True)
            y = y.to(ctx.device, non_blocking=True)
            sync_ctx = model.no_sync() if (ctx.distributed and micro < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                with (diag.capture(micro) if diag else nullcontext()), torch.amp.autocast(
                    device_type=ctx.device.type, dtype=amp_dtype, enabled=amp_enabled
                ):
                    out = model(x, labels=y, wilson_weight=args.wilson_weight, ponder_weight=args.ponder_weight)
                    loss = out["loss"] / args.grad_accum
                if diag:
                    diag.forward(loss, out)
                loss.backward()
                if diag:
                    diag.backward()
            ce_accum += out["ce_loss"].item() / args.grad_accum
            w_accum += out["wilson_loss"].item() / args.grad_accum

        if diag:
            diag.before_clip()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if diag:
            diag.after_clip(norm)
        opt.step()
        sched.step()
        if diag:
            diag.finish(ce_accum)
            if phase2 and not args.diag_replay and step == end_step:
                diag.save_progress(meta)

        if step in (1, args.steps) or step % max(1, min(100, args.eval_every)) == 0:
            g_ce = all_reduce_mean(ce_accum, ctx)
            g_w = all_reduce_mean(w_accum, ctx)
            elapsed = time.perf_counter() - t0
            tok_s = ((step - start_step) * eff_tokens_per_step) / max(elapsed, 1e-6)
            vram = torch.cuda.max_memory_allocated(ctx.device) / (1024 ** 2) if ctx.device.type == "cuda" else 0.0
            if ctx.is_master:
                ts = out["think_stats"]
                th_msg = f" | think={ts['think_depth_high_curv']:.2f}/{ts['think_depth_low_curv']:.2f}" if ts["think_depth_mean"] > 0 else ""
                print(
                    f"  step {step:5d}/{args.steps} | ce={g_ce:.4f} (ppl={math.exp(min(g_ce,20)):6.2f}) "
                    f"| wilson={g_w:.4f}{th_msg} | lr={sched.get_last_lr()[0]:.2e} | {tok_s:8.0f} tok/s | VRAM={vram:6.0f}MB"
                )
                history.append({
                    "step": step,
                    "ce_loss": round(g_ce, 4),
                    "wilson": round(g_w, 4),
                    "think_hi": round(ts["think_depth_high_curv"], 3),
                    "think_lo": round(ts["think_depth_low_curv"], 3),
                    "tok_s": round(tok_s, 1),
                })

        # Diagnostic runs publish their own evidence, never suite checkpoints
        # or rank-zero-only validation jobs while the other ranks are waiting.
        if not diag and (step % args.eval_every == 0 or step == args.steps):
            barrier(ctx)
            train_seconds = prior_seconds + time.perf_counter() - t0
            if ctx.is_master:
                ppls, val_w = evaluate_val_ppls(
                    model, data_dir / "val.bin", args.eval_lengths,
                    batch_size=1, device=ctx.device, amp_enabled=amp_enabled
                )
                print("  [VAL OOD PPL] " + " | ".join(f"L={L}: {v:.2f}" for L, v in ppls.items()) + f" | val_wilson={val_w:.4f}")
                raw = unwrap_model(model)
                ckpt_path = out_dir / "base_latest.pt"
                state = {
                    "stage": "base", "step": step, "model": raw.state_dict(),
                    "config": raw.cfg.to_dict(), "val_ppls": ppls,
                    "run_id": args.run_id, "target_steps": args.steps, "world_size": ctx.world_size,
                    "tokenizer_meta": {
                        "name": meta["tokenizer"], "byte_level": meta["byte_level"],
                        "hf_tokenizer": meta.get("hf_tokenizer"), "vocab_size": vocab_size,
                    },
                }
                if args.run_id and step < args.steps:
                    state.update(optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                                 history=history, train_time_s=train_seconds)
                tmp = ckpt_path.with_suffix(".pt.tmp")
                torch.save(state, tmp)
                tmp.replace(ckpt_path)
                del state
                summary = {
                    "stage": "base",
                    "run_id": args.run_id, "target_steps": args.steps, "completed": step == args.steps,
                    "checkpoint_sha256": _sha256_file(ckpt_path) if args.run_id else None,
                    "seed": args.seed, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                    "d_ff": raw.cfg.d_ff, "v62_d_ff": v62_width,
                    "arch": args.arch,
                    "preset": args.preset,
                    "params": n_params,
                    "world_size": ctx.world_size,
                    "steps": step,
                    "seq_len": args.seq_len,
                    "val_ppls": ppls,
                    "val_wilson_curvature": round(val_w, 5),
                    "peak_vram_mb": round(torch.cuda.max_memory_allocated(ctx.device) / (1024 ** 2), 1) if ctx.device.type == "cuda" else 0.0,
                    "train_time_s": round(train_seconds, 2),
                    "history": history,
                }
                tmp = out_dir / "base_results.json.tmp"
                tmp.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
                tmp.replace(out_dir / "base_results.json")
            model.train()
            barrier(ctx)
            t0 = time.perf_counter() - (train_seconds - prior_seconds)


if __name__ == "__main__":
    main()

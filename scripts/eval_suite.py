"""Unified Base & SFT Evaluation Suite + GPU VRAM/Throughput Scaling Profiler.

Modes:
  1. base_eval : OOD Context-Length PPL + Wilson Curvature Anomaly Test (clean vs corrupted text)
  2. sft_eval  : Held-out SFT Val Loss + GSM8K / Synthetic-Math `#### <ans>` Exact Match via generation
  3. scaling   : Peak VRAM (MB) & Throughput (tok/s) across lengths 512..8192 for all 5 architectures
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.pretrain_data import LMEvalStats, MemmapLMDataset
from data.sft_data import SFTDataset, load_sft_records, make_sft_collator
from data.tokenizer import HolonomyTokenizer
from holonomy_lm.models import ALL_ARCHS, HolonomyLM, ModelConfig, build_model


def load_ckpt_model(ckpt_path: str, device: torch.device) -> tuple[HolonomyLM, HolonomyTokenizer, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    cfg.use_checkpoint = False
    model = HolonomyLM(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    tok_meta = ckpt.get("tokenizer_meta", {"byte_level": False})
    tok = HolonomyTokenizer.from_meta(tok_meta)
    return model, tok, ckpt


def _extract_final_number(text: str) -> str | None:
    m = re.search(r"####\s*([-+]?\d[\d,\.]*)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,\.]*", text)
    return nums[-1].replace(",", "").strip() if nums else None


@torch.no_grad()
def run_base_eval(args, device: torch.device) -> dict:
    model, _, ckpt = load_ckpt_model(args.ckpt, device)
    amp_enabled = args.bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32
    val_bin = Path(args.data_dir) / "val.bin"
    meta_path = val_bin.with_name("meta.json")
    if meta_path.is_file() and ckpt.get("tokenizer_meta"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        saved = ckpt["tokenizer_meta"]
        for key in ("tokenizer", "vocab_size", "byte_level", "hf_tokenizer"):
            field = "name" if key == "tokenizer" else key
            if key in meta and field in saved and meta[key] != saved[field]:
                raise ValueError(f"Checkpoint and validation data disagree on {key}: {saved[field]} vs {meta[key]}")

    ppls = {}
    eval_counts = {}
    think_means, think_hi, think_lo = [], [], []
    for L in args.eval_lengths:
        ds = MemmapLMDataset(val_bin, seq_len=L, stride=L)
        stats = LMEvalStats()
        eval_counts[L] = stats.counts()
        if len(ds) < 1:
            continue
        loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=False)
        for idx, (x, y) in enumerate(loader):
            if idx >= args.eval_batches:
                break
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(x, labels=y, wilson_weight=0.0, ponder_weight=0.0)
            stats.add(out["ce_loss"].item(), y)
            ts = out["think_stats"]
            think_means.append(ts["think_depth_mean"])
            think_hi.append(ts["think_depth_high_curv"])
            think_lo.append(ts["think_depth_low_curv"])
        if stats.targets:
            ppls[L] = stats.perplexity()
            eval_counts[L] = stats.counts()

    # Cross-Scale Wilson Curvature Anomaly Test: coherent validation text vs locally shuffled text
    curv_report = {}
    if model.cfg.use_wilson_curvature:
        ds_c = MemmapLMDataset(val_bin, seq_len=min(256, max(args.eval_lengths)), stride=64)
        if len(ds_c) >= 1:
            x_clean = torch.stack([ds_c[i][0] for i in range(min(8, len(ds_c)))], dim=0).to(device)
            perm = torch.randperm(x_clean.shape[1], device=device)
            x_corrupt = x_clean[:, perm]
            d_clean = model.diagnose_curvature(x_clean)
            d_corrupt = model.diagnose_curvature(x_corrupt)
            curv_report = {
                "clean_mean_curvature": round(d_clean["mean_curvature"], 5),
                "corrupted_mean_curvature": round(d_corrupt["mean_curvature"], 5),
                "delta_curvature": round(d_corrupt["mean_curvature"] - d_clean["mean_curvature"], 5),
                "clean_mera_spectrum": {str(k): round(v, 5) for k, v in d_clean.get("mera_spectrum", {}).items()},
                "corrupted_mera_spectrum": {str(k): round(v, 5) for k, v in d_corrupt.get("mera_spectrum", {}).items()},
                "clean_rot_gate": round(d_clean.get("mean_rot_gate", 0.0), 4),
                "corrupted_rot_gate": round(d_corrupt.get("mean_rot_gate", 0.0), 4),
                "clean_think_depth": round(d_clean["think_stats"]["think_depth_mean"], 4),
                "corrupted_think_depth": round(d_corrupt["think_stats"]["think_depth_mean"], 4),
            }

    # Test-Time Latent Compute Scaling Curve (K = 1, 2, 3, 4, 6 without retraining or CoT tokens!)
    tt_scaling = {}
    if model.eq_block is not None:
        L_tt = min(1024, max(args.eval_lengths))
        ds_tt = MemmapLMDataset(val_bin, seq_len=L_tt, stride=L_tt)
        if len(ds_tt) >= 1:
            tt_loader = DataLoader(ds_tt, batch_size=min(args.batch_size, len(ds_tt)), shuffle=False)
            tt_batches = [(x.to(device), y.to(device)) for idx, (x, y) in enumerate(tt_loader) if idx < args.eval_batches]
            for K_test in (1, 2, 3, 4, 6, 8):
                k_stats, k_steps = LMEvalStats(), []
                for bx, by in tt_batches:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        o_k = model(bx, labels=by, wilson_weight=0.0, ponder_weight=0.0, think_steps_override=K_test)
                    k_stats.add(o_k["ce_loss"].item(), by)
                    k_steps.append(o_k["think_stats"]["think_depth_mean"])
                if k_stats.targets:
                    tt_scaling[str(K_test)] = {
                        "ppl": k_stats.perplexity(),
                        "avg_steps": round(sum(k_steps) / len(k_steps), 3),
                    }

    # Optional V7-Continuous geometric compatibility diagnostics (zero cost on non-V7 models!)
    v7_geom_report = {}
    if getattr(model.cfg, "closed_loop_mode", "none") == "closed_loop_c":
        L_g = min(1024, max(args.eval_lengths))
        ds_g = MemmapLMDataset(val_bin, seq_len=L_g, stride=L_g)
        if len(ds_g) >= 1:
            x_g = torch.stack([ds_g[i][0] for i in range(min(4, len(ds_g)))], dim=0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                v7_geom_report = model.diagnose_v7_geometry(x_g)

    avg_m = sum(think_means) / max(len(think_means), 1)
    avg_hi = sum(think_hi) / max(len(think_hi), 1)
    avg_lo = sum(think_lo) / max(len(think_lo), 1)
    res = {
        "mode": "base_eval",
        "arch": model.cfg.arch,
        "params": model.num_parameters(),
        "ckpt": args.ckpt,
        "checkpoint_step": ckpt.get("step"),
        "eval_counts": eval_counts,
        "eval_batch_limit": args.eval_batches,
        "ood_ppls": ppls,
        "avg_think_steps_used": round(avg_m, 3),
        "think_depth_high_curv": round(avg_hi, 3),
        "think_depth_low_curv": round(avg_lo, 3),
        "curv_driven_think_gap": round(avg_hi - avg_lo, 4),
        "wilson_curvature_anomaly": curv_report,
        "test_time_scaling_ppl": tt_scaling,
        "v7_geom_stats": v7_geom_report,
    }
    print(json.dumps(res, indent=2))
    return res


@torch.no_grad()
def run_sft_eval(args, device: torch.device) -> dict:
    model, tok, _ = load_ckpt_model(args.ckpt, device)
    amp_enabled = args.bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32

    _, val_recs = load_sft_records(args.sft_dataset, max_samples=args.max_samples, seed=42)
    val_ds = SFTDataset(val_recs, tok, max_seq_len=args.max_seq_len)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=make_sft_collator(tok.special.pad_id))

    losses = []
    for idx, (x, y) in enumerate(val_loader):
        if idx >= args.eval_batches:
            break
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(x, labels=y, wilson_weight=0.0)
        losses.append(out["ce_loss"].item())
    mean_loss = sum(losses) / max(len(losses), 1)

    # Generative Exact-Match Evaluation on records containing numeric `#### <ans>` answers
    gen_recs = [r for r in val_recs if "####" in r.get("output", "")][: args.num_gen_eval]
    em_hits = 0
    samples = []
    for r in gen_recs:
        p_ids = torch.tensor([tok.format_sft_prompt(r["instruction"], r.get("input", ""))], device=device)
        gen_ids = model.generate(p_ids, max_new_tokens=args.max_new_tokens, temperature=0.0, eos_token_id=tok.special.eos_id)
        pred_text = tok.decode(gen_ids[0, p_ids.shape[1]:].tolist())
        gold_num = _extract_final_number(r["output"])
        pred_num = _extract_final_number(pred_text)
        ok = (gold_num is not None) and (pred_num == gold_num)
        em_hits += int(ok)
        if len(samples) < 3:
            samples.append({"q": r["instruction"][:100], "gold": gold_num, "pred": pred_num, "text": pred_text[:140]})

    # Optional Test-Time Latent Compute Scaling on Held-Out SFT/GSM8K Val
    tt_sft = {}
    if model.eq_block is not None:
        sft_batches = [(x.to(device), y.to(device)) for idx, (x, y) in enumerate(val_loader) if idx < args.eval_batches]
        for K_test in (1, 2, 3, 4, 6):
            k_losses, k_steps = [], []
            for bx, by in sft_batches:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    o_k = model(bx, labels=by, wilson_weight=0.0, ponder_weight=0.0, think_steps_override=K_test)
                k_losses.append(o_k["ce_loss"].item())
                k_steps.append(o_k["think_stats"]["think_depth_mean"])
            if k_losses:
                tt_sft[str(K_test)] = {
                    "ppl": round(math.exp(min(sum(k_losses) / len(k_losses), 20.0)), 3),
                    "avg_steps": round(sum(k_steps) / len(k_steps), 3),
                }

    em_pct = round(100.0 * em_hits / max(len(gen_recs), 1), 2) if gen_recs else None
    res = {
        "mode": "sft_eval",
        "arch": model.cfg.arch,
        "params": model.num_parameters(),
        "ckpt": args.ckpt,
        "sft_dataset": args.sft_dataset,
        "val_ce_loss": round(mean_loss, 4),
        "val_ppl": round(math.exp(min(mean_loss, 20.0)), 3),
        "numeric_exact_match_pct": em_pct,
        "num_gen_evaluated": len(gen_recs),
        "test_time_scaling_ppl": tt_sft,
        "samples": samples,
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def run_scaling_profile(args, device: torch.device) -> dict:
    amp_enabled = args.bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32
    vocab_size = 50304 if device.type == "cuda" else 320
    lengths = args.eval_lengths if args.eval_lengths else ([512, 1024, 2048, 4096, 8192] if device.type == "cuda" else [64, 128, 256])

    if device.type == "cuda":
        free_b, total_b = torch.cuda.mem_get_info(device)
        print(f">>> GPU: {torch.cuda.get_device_name(device)} | free_VRAM={free_b/(1024**2):.0f} MB / total={total_b/(1024**2):.0f} MB")

    report = {"mode": "scaling", "preset": args.preset, "device": str(device), "bf16": amp_enabled, "archs": {}}
    for arch in args.archs:
        model = build_model(arch, preset=args.preset, vocab_size=vocab_size, use_checkpoint=args.grad_checkpoint).to(device)
        n_params = model.num_parameters()
        print(f"\n>>> Scaling Profile: {arch} ({args.preset}, {n_params:,} params, ckpt={args.grad_checkpoint})")
        a_res = {"params": n_params, "lengths": {}}
        for T in lengths:
            x = out = None
            try:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                x = torch.randint(0, vocab_size, (args.batch_size, T), device=device)
                for _ in range(2):
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out = model(x, labels=x)
                    out["loss"].backward()
                    out = None
                    model.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                iters = 5 if device.type == "cuda" else 2
                for _ in range(iters):
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        out = model(x, labels=x)
                    out["loss"].backward()
                    out = None
                    model.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dt = (time.perf_counter() - t0) / iters
                tok_s = (args.batch_size * T) / dt
                vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
                print(f"    T={T:5d} | {tok_s:9.1f} tok/s | {dt*1000:7.1f} ms | peak_VRAM={vram:7.1f} MB")
                a_res["lengths"][T] = {"tok_s": round(tok_s, 1), "step_ms": round(dt * 1000, 1), "peak_vram_mb": round(vram, 1)}
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"    T={T:5d} | OOM")
                    a_res["lengths"][T] = {"error": "OOM"}
                else:
                    raise
            finally:
                x = out = None
                model.zero_grad(set_to_none=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        report["archs"][arch] = a_res
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Holonomy-LM Unified Base & SFT Evaluation Suite")
    p.add_argument("--mode", type=str, required=True, choices=["base_eval", "sft_eval", "scaling"])
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--data-dir", type=str, default="data_cache/synthetic")
    p.add_argument("--sft-dataset", type=str, default="gsm8k")
    p.add_argument("--max-samples", type=int, default=2000)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--eval-lengths", nargs="+", type=int, default=[512, 1024, 2048])
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--num-gen-eval", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--preset", type=str, default="base")
    p.add_argument("--archs", nargs="+", default=["holonomy_full", "holonomy_pure", "deltanet_hybrid", "mamba_hybrid", "llama_rope"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out", type=str, default="eval_results.json")
    args = p.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    if args.mode == "base_eval":
        res = run_base_eval(args, device)
    elif args.mode == "sft_eval":
        res = run_sft_eval(args, device)
    else:
        res = run_scaling_profile(args, device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"\nSaved evaluation report to {out_path.resolve()}")


if __name__ == "__main__":
    main()

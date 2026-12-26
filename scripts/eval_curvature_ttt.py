"""Holonomy-LM V4-Phase 1 Benchmark: Curvature-Driven Online Test-Time Gauge Training (Curvature-TTT).

Runs directly on EXISTING trained checkpoints (e.g., 135M `base_base_holonomy_full`, `base_base_deltanet_hybrid`,
`base_base_llama_rope`) on 1 GPU in ~5-10 minutes with ZERO retraining!

Evaluates 4 comprehensive, strictly causal (ZERO future leakage!) test suites:
  1. Real Held-Out Long-Context Streams (`val.bin` at L=4096 & L=8192, window=256 -> 16 & 32 chunks)
  2. Cross-Domain OOD Shift Streams:
     - `wikitext103_ood` (auto-enabled if `data_cache/wikitext103_bpe/val.bin` exists)
     - `ood_novel_dsl` (~3,200 tokens of a custom unseen programming DSL with repeated local conventions)
     - `ood_symbolic_spec` (~3,200 tokens of formal algebraic protocol specs & repeated notation)
     - `ood_regime_shift` (Clean Prose C0-3 -> Corrupted Noise Burst C4-5 -> Clean Python Recovery C6-11)
  3. Unsupervised Pure-Geometry Anti-Collapse & Surgical Scope Audit:
     - Zero-label `curvature_only` (Wilson curvature drop + Lie-algebra generator norm retention ~1.00!)
     - Surgical `gauge_only` (~1.6% pure geometric parameters!) vs `all_mixers`
  4. Real Qualitative Before-vs-After I/O Continuation (`adapt_prefix_and_generate`) on an unseen DSL!

Usage (on GPU server, right on existing 135M checkpoints!):
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_curvature_ttt.py --runs-dir runs --bf16 --out-dir runs

  # Or specify checkpoints & data explicitly:
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_curvature_ttt.py \
      --ckpts runs/base_base_holonomy_full/base_latest.pt \
              runs/base_base_deltanet_hybrid/base_latest.pt \
              runs/base_base_llama_rope/base_latest.pt \
      --data-dir data_cache/general_code_mix_600m_bpe \
      --bf16 --out-dir runs
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.tokenizer import HolonomyTokenizer
from holonomy_lm.curvature_ttt import CurvatureTTTEngine, TTTConfig
from holonomy_lm.meta_ttt import MetaCurvatureTTTEngine, MetaGaugePlasticity, MetaTTTConfig
from holonomy_lm.models import HolonomyLM, ModelConfig


# ---------------------------------------------------------------------------
# 1. Deterministic Built-in OOD Streams (Zero Download Required!)
# ---------------------------------------------------------------------------

def build_novel_dsl_stream(n_modules: int = 24) -> str:
    """~3,200-token unseen engineering DSL with consistent local syntax, decorators & error codes.

    A frozen pretrained model has NEVER seen `@holon_kernel`, `gauge_bind`, `flux_emit`, or `ERR_GAUGE_*`.
    A strictly causal online TTT model should rapidly learn these conventions across chunks!
    """
    header = (
        "# ======================================================================\n"
        "# HOLON-DSL v4.1: Distributed Gauge-Frame Telemetry Pipeline Specification\n"
        "# Convention: Every kernel uses @holon_kernel(fiber=..., order=...) and\n"
        "# binds inputs via gauge_bind(), emits telemetry via flux_emit(), and\n"
        "# returns HolonResult(status='OK_GAUGE', frame_id=..., checksum=...).\n"
        "# ======================================================================\n\n"
        "from holon_runtime import holon_kernel, gauge_bind, flux_emit, HolonResult\n"
        "from holon_runtime.errors import ERR_GAUGE_DRIFT, ERR_GAUGE_NORM, ERR_GAUGE_PARITY\n\n"
    )
    fibers = ["SPIN4_LEFT", "SPIN4_RIGHT", "STATIC_KV", "MACRO_WILSON"]
    metrics = ["latency_us", "packet_flux", "thermal_c", "voltage_mv", "queue_depth", "parity_err"]
    blocks = [header]
    for i in range(1, n_modules + 1):
        fiber = fibers[i % len(fibers)]
        metric = metrics[i % len(metrics)]
        metric2 = metrics[(i + 2) % len(metrics)]
        err_code = ["ERR_GAUGE_DRIFT", "ERR_GAUGE_NORM", "ERR_GAUGE_PARITY"][i % 3]
        thresh = 100 + (i * 17) % 240
        order = 2 + (i % 4)
        blk = (
            f"@holon_kernel(fiber='{fiber}', order={order}, shard_id={i:02d})\n"
            f"def kernel_stage_{i:02d}(frame_ctx, raw_packet):\n"
            f"    \"\"\"Stage {i:02d}: transport {metric} and {metric2} along {fiber} fiber.\"\"\"\n"
            f"    bound = gauge_bind(frame_ctx, slot='SLOT_{i:02d}', primary='{metric}', aux='{metric2}')\n"
            f"    if bound.curvature > {thresh / 1000.0:.3f}:\n"
            f"        flux_emit(bound.frame_id, tag='ALERT_{i:02d}', code={err_code}, value=bound.curvature)\n"
            f"        return HolonResult(status={err_code}, frame_id=bound.frame_id, checksum=bound.crc_hex)\n"
            f"    rotated = bound.parallel_transport(order={order}, preserve_norm=True)\n"
            f"    score = rotated.reduce_scalar('{metric}') - 0.25 * rotated.reduce_scalar('{metric2}')\n"
            f"    flux_emit(bound.frame_id, tag='STAGE_{i:02d}_OK', code='OK_GAUGE', value=score)\n"
            f"    return HolonResult(status='OK_GAUGE', frame_id=bound.frame_id, checksum=rotated.crc_hex)\n\n"
        )
        blocks.append(blk)
    return "".join(blocks)


def build_symbolic_spec_stream(n_sections: int = 24) -> str:
    """~3,200-token structured formal algebraic protocol specification with repeated symbolic laws."""
    header = (
        "PROTOCOL SPEC: ZETA-HOLONOMY PACKET VERIFICATION STANDARD (REV 9.4)\n"
        "Notation: [FRAME::k] denotes epoch k; PHI_OP(a, b) denotes non-commutative composition;\n"
        "INV_NORM(u) == 1.000 asserts unit-sphere invariance; VERDICT ::= PASS_WILSON | FAIL_WILSON.\n\n"
    )
    ops = ["SWAP_AXIS", "FLIP_PARITY", "ROT_QUAT", "SHIFT_EPOCH"]
    rings = ["RING_ALPHA", "RING_BETA", "RING_GAMMA", "RING_DELTA"]
    parts = [header]
    for k in range(1, n_sections + 1):
        op1 = ops[k % len(ops)]
        op2 = ops[(k + 1) % len(ops)]
        ring = rings[k % len(rings)]
        eps = 0.010 + 0.002 * (k % 9)
        chk = (k * 73 + 19) % 997
        sec = (
            f"SECTION {k:02d} :: [FRAME::{k:03d}] IN {ring}\n"
            f"  AXIOM_{k:02d}.1: U_micro = PHI_OP({op1}, {op2}) acting on state_vec[{k:02d}].\n"
            f"  AXIOM_{k:02d}.2: U_macro = COARSE_MAP({ring}, window=32, epoch={k:03d}).\n"
            f"  INVARIANT : INV_NORM(U_micro) == 1.000 AND INV_NORM(U_macro) == 1.000.\n"
            f"  CURVATURE : KAPPA[{k:03d}] = 1.0 - TRACE_NORM(U_macro^T * U_micro).\n"
            f"  RULE_{k:02d}   : IF KAPPA[{k:03d}] <= {eps:.3f} THEN VERDICT = PASS_WILSON (CRC={chk:03d})\n"
            f"              ELSE VERDICT = FAIL_WILSON -> TRIGGER RELAX_STEP(depth=3, ring={ring}).\n\n"
        )
        parts.append(sec)
    return "".join(parts)


def build_regime_shift_stream(tok: HolonomyTokenizer, window_size: int = 256) -> tuple[torch.Tensor, dict]:
    """Construct a 12-chunk (3,072-token) non-stationary stream:
      - Phase A (Chunks 0..3): Clean coherent systems architecture prose
      - Phase B (Chunks 4..5): Sudden mid-stream CORRUPTED / SHUFFLED noise burst
      - Phase C (Chunks 6..11): Clean recovery into a structured Python algorithms module!
    """
    prose_para = (
        "Modern distributed storage engines separate the consensus log from the read index so that "
        "write throughput scales linearly with available NVMe bandwidth. Each replica appends incoming "
        "mutations to an immutable write-ahead log, computes a rolling cryptographic digest over the "
        "segment header, and broadcasts compact commit certificates to peer nodes across the cluster. "
        "When a follower lags behind the leader by more than two checkpoint epochs, it requests a "
        "compressed snapshot delta rather than replaying every fine-grained mutation individually. "
        "Backpressure controllers monitor tail latency percentiles alongside queue depth so transient "
        "garbage collection pauses do not trigger spurious leader elections or cascading retries. "
    )
    prose_blocks = []
    for i in range(1, 20):
        prose_blocks.append(
            f"Chapter {i}: Fault-Tolerant Replication Stage {i}. "
            + prose_para
            + f"In configuration tier {i}, quorum acknowledgment requires {2 + (i % 3)} replicas "
            f"within a {15 + i * 2} millisecond heartbeat budget before advancing commit index {i * 1000}.\n\n"
        )
    prose_ids = tok.encode("".join(prose_blocks))

    code_blocks = [
        "# Phase C: Clean Python Algorithms & Graph Engine\n"
        "from collections import deque\nfrom typing import Dict, List, Tuple\n\n"
    ]
    for i in range(1, 28):
        code_blocks.append(
            f"def shortest_path_stage_{i:02d}(graph: Dict[str, List[Tuple[str, int]]], start: str) -> Dict[str, int]:\n"
            f"    \"\"\"Compute bounded hop distances for routing partition {i:02d}.\"\"\"\n"
            f"    dist: Dict[str, int] = {{start: 0}}\n"
            f"    queue = deque([start])\n"
            f"    while queue:\n"
            f"        node = queue.popleft()\n"
            f"        base_cost = dist[node]\n"
            f"        for nxt, weight in graph.get(node, []):\n"
            f"            cand = base_cost + max(1, weight)\n"
            f"            if nxt not in dist or cand < dist[nxt]:\n"
            f"                dist[nxt] = cand\n"
            f"                queue.append(nxt)\n"
            f"    return dist\n\n"
        )
    code_ids = tok.encode("".join(code_blocks))

    n_a = 4 * window_size
    n_b = 2 * window_size
    n_c = 6 * window_size
    assert len(prose_ids) >= n_a + n_b, f"prose_ids too short: {len(prose_ids)}"
    assert len(code_ids) >= n_c, f"code_ids too short: {len(code_ids)}"

    phase_a = list(prose_ids[:n_a])
    phase_b = list(prose_ids[n_a : n_a + n_b])
    rng = random.Random(2026)
    rng.shuffle(phase_b)  # Deterministic severe token-order corruption!
    phase_c = list(code_ids[:n_c])

    full_ids = torch.tensor(phase_a + phase_b + phase_c, dtype=torch.long)
    meta = {
        "phase_a_chunks": [0, 1, 2, 3],
        "phase_b_corrupt_chunks": [4, 5],
        "phase_c_recovery_chunks": [6, 7, 8, 9, 10, 11],
        "total_tokens": len(full_ids),
    }
    return full_ids, meta


def build_qualitative_dsl_case() -> tuple[str, str, list[str]]:
    """Build a ~1,500-token unseen DSL prefix + gold continuation to test `adapt_prefix_and_generate`."""
    prefix = build_novel_dsl_stream(n_modules=4)
    prompt_tail = (
        "@holon_kernel(fiber='SPIN4_RIGHT', order=3, shard_id=05)\n"
        "def kernel_stage_05(frame_ctx, raw_packet):\n"
        "    \"\"\"Stage 05: transport parity_err and packet_flux along SPIN4_RIGHT fiber.\"\"\"\n"
    )
    gold_cont = (
        "    bound = gauge_bind(frame_ctx, slot='SLOT_05', primary='parity_err', aux='packet_flux')\n"
        "    if bound.curvature > 0.185:\n"
        "        flux_emit(bound.frame_id, tag='ALERT_05', code=ERR_GAUGE_PARITY, value=bound.curvature)\n"
        "        return HolonResult(status=ERR_GAUGE_PARITY, frame_id=bound.frame_id, checksum=bound.crc_hex)\n"
        "    rotated = bound.parallel_transport(order=3, preserve_norm=True)\n"
        "    score = rotated.reduce_scalar('parity_err') - 0.25 * rotated.reduce_scalar('packet_flux')\n"
        "    flux_emit(bound.frame_id, tag='STAGE_05_OK', code='OK_GAUGE', value=score)\n"
        "    return HolonResult(status='OK_GAUGE', frame_id=bound.frame_id, checksum=rotated.crc_hex)\n"
    )
    key_tokens = ["gauge_bind", "SLOT_05", "flux_emit", "HolonResult", "parallel_transport", "OK_GAUGE"]
    return prefix + prompt_tail, gold_cont, key_tokens


# ---------------------------------------------------------------------------
# 2. Checkpoint Loading, Val Shard Sampling & Mode Runners
# ---------------------------------------------------------------------------

def discover_checkpoints(runs_dir: Path, prefer_prefix: str = "base_base_") -> list[tuple[str, Path]]:
    """Auto-discover trained checkpoints under runs_dir (prefers 135M `base_base_*`, falls back to `base_small_*`)."""
    found = []
    if not runs_dir.is_dir():
        return found

    for prefix in (prefer_prefix, "base_small_", "sft_base_", "sft_small_"):
        matches = []
        for sub in sorted(runs_dir.iterdir()):
            if not sub.is_dir() or not sub.name.startswith(prefix):
                continue
            for fn in ("base_latest.pt", "sft_latest.pt", "latest.pt"):
                p = sub / fn
                if p.is_file():
                    matches.append((sub.name, p))
                    break
        if matches:
            found = matches
            break
    return found


def load_ckpt(ckpt_path: Path, device: torch.device) -> tuple[HolonomyLM, HolonomyTokenizer]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    cfg.use_checkpoint = False
    model = HolonomyLM(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    tok = HolonomyTokenizer.from_meta(ckpt.get("tokenizer_meta", {"byte_level": False}))
    return model, tok


def load_meta_ckpt(
    meta_ckpt_path: Path, device: torch.device
) -> tuple[HolonomyLM, MetaGaugePlasticity, MetaTTTConfig, HolonomyTokenizer, dict]:
    ckpt = torch.load(str(meta_ckpt_path), map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    cfg.use_checkpoint = False
    model = HolonomyLM(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    meta_cfg = MetaTTTConfig.from_dict(ckpt["meta_config"])
    plast_sd = ckpt["plasticity"]
    if "curv_fc1.weight" in plast_sd:
        meta_cfg.feature_dim = int(plast_sd["curv_fc1.weight"].shape[1])
    # Auto-detect V5.0/V5.1 vs V6 Damped-Momentum & Learnable Shield for 100% strict=True compat!
    meta_cfg.use_momentum = "logit_momentum" in plast_sd
    meta_cfg.learnable_shield = "raw_shield_frac" in plast_sd
    plasticity = MetaGaugePlasticity(model, meta_cfg).to(device)
    plasticity.load_state_dict(plast_sd, strict=True)
    plasticity.eval()
    tok = HolonomyTokenizer.from_meta(ckpt.get("tokenizer_meta", {"byte_level": False}))
    return model, plasticity, meta_cfg, tok, ckpt.get("plasticity_summary", plasticity.summarize())


def sample_val_sequences(val_bin: Path, seq_len: int, n_docs: int, max_vocab: int | None = None) -> list[torch.Tensor]:
    if not val_bin.is_file():
        return []
    meta_p = val_bin.parent / "meta.json"
    dtype_str = "uint16"
    if meta_p.is_file():
        dtype_str = json.loads(meta_p.read_text(encoding="utf-8")).get("dtype", "uint16")
    np_dtype = np.uint16 if dtype_str == "uint16" else np.uint32
    arr = np.memmap(val_bin, dtype=np_dtype, mode="r")
    total = int(arr.shape[0])
    if total < seq_len:
        return []
    # Spread evenly across validation shard to capture diverse topics/code documents
    max_start = total - seq_len
    if n_docs == 1:
        starts = [0]
    else:
        stride = max(seq_len, max_start // max(n_docs, 1))
        starts = [min(i * stride, max_start) for i in range(n_docs)]
    seqs = []
    seen = set()
    for st in starts:
        if st in seen:
            continue
        seen.add(st)
        seq = torch.from_numpy(np.array(arr[st : st + seq_len], dtype=np.int64))
        if max_vocab is not None and int(seq.max().item()) >= max_vocab:
            raise ValueError(
                f"Token ID {int(seq.max().item())} >= vocab_size={max_vocab} in {val_bin} (dtype={dtype_str})!"
            )
        seqs.append(seq)
    return seqs


def aggregate_doc_results(doc_results: list[dict]) -> dict:
    """Aggregate streaming TTT results across multiple documents with exact token-weighted NLL."""
    assert doc_results
    tot_tok = sum(r["total_tokens"] for r in doc_results)
    overall_nll = sum(r["overall_nll"] * r["total_tokens"] for r in doc_results) / max(tot_tok, 1)

    # Chunk-level weighted average across docs
    max_c = min(len(r["per_chunk"]) for r in doc_results)
    chunk_curve_ppl = []
    chunk_curve_kappa = []
    chunk_curve_lrm = []
    later_nll_sum = 0.0
    later_tok_cnt = 0
    half_nll_sum = 0.0
    half_tok_cnt = 0
    half_start = max(1, max_c // 2)

    for ci in range(max_c):
        c_toks = sum(r["per_chunk"][ci]["n_tokens"] for r in doc_results)
        c_nll = sum(r["per_chunk"][ci]["nll"] * r["per_chunk"][ci]["n_tokens"] for r in doc_results) / max(c_toks, 1)
        chunk_curve_ppl.append(round(math.exp(min(c_nll, 20.0)), 3))
        chunk_curve_kappa.append(round(sum(r["per_chunk"][ci]["kappa_before"] for r in doc_results) / len(doc_results), 5))
        chunk_curve_lrm.append(round(sum(r["per_chunk"][ci]["lr_mult"] for r in doc_results) / len(doc_results), 3))
        if ci >= 1:
            later_nll_sum += c_nll * c_toks
            later_tok_cnt += c_toks
        if ci >= half_start:
            half_nll_sum += c_nll * c_toks
            half_tok_cnt += c_toks

    later_nll = later_nll_sum / max(later_tok_cnt, 1) if later_tok_cnt > 0 else overall_nll
    half_nll = half_nll_sum / max(half_tok_cnt, 1) if half_tok_cnt > 0 else overall_nll

    n_d = len(doc_results)
    mean_kb = sum(r["mean_kappa_before"] for r in doc_results) / n_d
    mean_ka = sum(r["mean_kappa_after"] for r in doc_results) / n_d
    n_chunks_total = sum(r["n_chunks"] for r in doc_results)
    return {
        "n_docs": n_d,
        "seq_len": doc_results[0]["seq_len"],
        "window_size": doc_results[0]["window_size"],
        "n_chunks": max_c,
        "n_fast_params": doc_results[0]["n_fast_params"],
        "pct_fast_params": doc_results[0]["pct_fast_params"],
        "overall_nll": round(overall_nll, 5),
        "overall_ppl": round(math.exp(min(overall_nll, 20.0)), 3),
        "first_chunk_ppl": chunk_curve_ppl[0],
        "later_chunks_ppl": round(math.exp(min(later_nll, 20.0)), 3),
        "last_half_ppl": round(math.exp(min(half_nll, 20.0)), 3),
        "mean_kappa_before": round(mean_kb, 6),
        "mean_kappa_after": round(mean_ka, 6),
        "kappa_change_pct": round(100.0 * (mean_ka - mean_kb) / max(mean_kb, 1e-6), 2) if mean_kb > 1e-6 else 0.0,
        "gen_rms_retention": round(sum(r["gen_rms_retention"] for r in doc_results) / n_d, 4),
        "rot_gate_retention": round(sum(r["rot_gate_retention"] for r in doc_results) / n_d, 4),
        "mean_lr_mult": round(sum(r["mean_lr_mult"] for r in doc_results) / n_d, 3),
        "eval_ms_per_chunk": round(sum(r["total_eval_ms"] for r in doc_results) / max(n_chunks_total, 1), 2),
        "adapt_ms_per_chunk": round(sum(r["total_adapt_ms"] for r in doc_results) / max(n_chunks_total, 1), 2),
        "chunk_curve_ppl": chunk_curve_ppl,
        "chunk_curve_kappa": chunk_curve_kappa,
        "chunk_curve_lr_mult": chunk_curve_lrm,
    }


def regime_phase_summary(seq_res: dict, meta: dict) -> dict:
    """Compute exact token-weighted PPL, mean kappa, mean lr_mult, shielded count, and C6 immediate recovery."""
    chunks = seq_res["per_chunk"]

    def _agg(indices: list[int]) -> dict:
        sel = [chunks[i] for i in indices if i < len(chunks)]
        toks = sum(c["n_tokens"] for c in sel)
        nll = sum(c["nll"] * c["n_tokens"] for c in sel) / max(toks, 1)
        return {
            "ppl": round(math.exp(min(nll, 20.0)), 3),
            "mean_kappa": round(sum(c["kappa_before"] for c in sel) / max(len(sel), 1), 5),
            "mean_lr_mult": round(sum(c["lr_mult"] for c in sel) / max(len(sel), 1), 3),
            "shielded_chunks": sum(1 for c in sel if c.get("shielded", False)),
        }

    c6_idx = meta["phase_c_recovery_chunks"][0]
    c6_ppl = chunks[c6_idx]["ppl"] if c6_idx < len(chunks) else 0.0
    return {
        "phase_a_clean": _agg(meta["phase_a_chunks"]),
        "phase_b_corrupt": _agg(meta["phase_b_corrupt_chunks"]),
        "phase_c_first_chunk_ppl": round(c6_ppl, 3),
        "phase_c_recovery": _agg(meta["phase_c_recovery_chunks"]),
        "overall_ppl": seq_res["overall_ppl"],
        "gen_rms_retention": seq_res["gen_rms_retention"],
    }


def modes_for_model(model: HolonomyLM, args) -> list[tuple[str, TTTConfig]]:
    """Build the controlled matrix of TTT modes for each architecture."""
    base_kw = dict(
        window_size=args.window_size,
        inner_steps=args.inner_steps,
        lr=args.lr,
        wilson_weight=args.wilson_weight,
        norm_preserve_weight=args.norm_preserve_weight,
        anchor_weight=args.anchor_weight,
        anchor_decay=args.anchor_decay,
        curv_lr_gain=args.curv_lr_gain,
        bf16=args.bf16,
    )
    cfgs: list[tuple[str, TTTConfig]] = [
        ("frozen", TTTConfig(mode="frozen", param_scope="all_mixers", **base_kw)),
        ("causal_lm_mixers", TTTConfig(mode="causal_lm", param_scope="all_mixers", **base_kw)),
    ]
    if model.cfg.use_wilson_curvature:
        # V4-Phase 1.5: pure zero-label curvature_only restricted strictly to `connection_only`
        # (gauge_proj + rot_gate_proj, ~1.0% params) to block representation-smoothing degeneracy!
        curv_kw = dict(base_kw, inner_steps=args.curv_steps, lr=args.curv_lr, norm_preserve_weight=1.0)
        cfgs.append(
            ("curvature_only_connection", TTTConfig(mode="curvature_only", param_scope="connection_only", **curv_kw))
        )
        cfgs.append(("holonomy_joint_mixers", TTTConfig(mode="holonomy_joint", param_scope="all_mixers", **base_kw)))
        cfgs.append(("holonomy_joint_gauge_only", TTTConfig(mode="holonomy_joint", param_scope="gauge_only", **base_kw)))
    return cfgs


# ---------------------------------------------------------------------------
# 3. Markdown Report Generator
# ---------------------------------------------------------------------------

def render_markdown_report(report: dict) -> str:
    lines = [
        "# Holonomy-LM V4-Phase 1: Curvature-Driven Online Test-Time Gauge Training (`Curvature-TTT`) Report",
        "",
        f"- **Device**: `{report['device']}` | **bf16**: `{report['bf16']}` | **Window**: `{report['window_size']}` tokens | **Base LR**: `{report['lr']}` | **Inner Steps**: `{report['inner_steps']}`",
        "- **Strict Zero-Leakage Protocol**: Every chunk $c$ is evaluated FIRST under $\\theta_c$ (including cross-boundary token $t_0$) BEFORE updating $\\theta_c \\to \\theta_{c+1}$ on already-observed chunk $c$. Base weights $\\theta_0$ are restored bit-identically between documents.",
        "",
    ]

    # Section 1: Real Val Long-Horizon Suites + OOD Suites
    for suite_name, suite_data in report["suites"].items():
        if not suite_data:
            continue
        lines.append(f"## Suite: `{suite_name}`")
        lines.append("")
        lines.append(
            "| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |"
        )
        lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        for run_name, run_modes in suite_data.items():
            arch = report["models"][run_name]["arch"]
            f_half = run_modes.get("frozen", {}).get("last_half_ppl", None)
            for m_label, m_res in run_modes.items():
                delta_str = "—"
                if m_label != "frozen" and f_half and f_half > 0:
                    dp = m_res["last_half_ppl"] - f_half
                    dpct = 100.0 * dp / f_half
                    delta_str = f"{dp:+.2f} ({dpct:+.1f}%)"
                fp_str = "0%" if m_label == "frozen" else f"{m_res['pct_fast_params']:.1f}% ({m_res['n_fast_params']/1e6:.1f}M)"
                lines.append(
                    f"| `{run_name}` | `{arch}` | `{m_label}` | {fp_str} | "
                    f"**{m_res['overall_ppl']:.2f}** | {m_res['later_chunks_ppl']:.2f} | **{m_res['last_half_ppl']:.2f}** | "
                    f"{delta_str} | {m_res['kappa_change_pct']:+.1f}% | {m_res['gen_rms_retention']:.3f} | "
                    f"{m_res['mean_lr_mult']:.2f}x | {m_res['eval_ms_per_chunk']:.1f} / {m_res['adapt_ms_per_chunk']:.1f} |"
                )
        lines.append("")

        # Compact chunk-by-chunk trajectory for every Holonomy run (incl. V5 Meta-TTT if evaluated!)
        hol_runs = [rn for rn in suite_data if "holonomy" in report["models"][rn]["arch"]]
        for hr in hol_runs:
            lines.append(f"**Chunk-by-Chunk PPL Trajectory (`{hr}`)**:")
            lines.append("")
            for m_label in ("frozen", "curvature_only_connection", "causal_lm_mixers", "holonomy_joint_mixers", "holonomy_joint_gauge_only", "meta_curvature_ttt"):
                if m_label in suite_data[hr]:
                    curve = suite_data[hr][m_label]["chunk_curve_ppl"]
                    stride = max(1, len(curve) // 8)
                    pts = [f"C{i}:{curve[i]:.1f}" for i in range(0, len(curve), stride)]
                    if (len(curve) - 1) % stride != 0:
                        pts.append(f"C{len(curve)-1}:{curve[-1]:.1f}")
                    lines.append(f"- `{m_label}`: " + " → ".join(pts))
            lines.append("")

    # Section 2: Non-Stationary Regime Shift Suite
    if report.get("regime_shift"):
        lines.append("## Suite: Non-Stationary Regime Shift (`Clean Prose C0-3 → Corrupt Burst C4-5 → Clean Python Recovery C6-11`)")
        lines.append("")
        lines.append("| Run | Mode | Phase A Clean PPL (κ / LR×) | Phase B Corrupt PPL (κ / LR× / Shield) | C6 Immediate Recovery | Phase C Mean PPL (κ / LR×) | Gen-Norm Ret. |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for run_name, run_modes in report["regime_shift"].items():
            for m_label, r in run_modes.items():
                pa, pb, pc = r["phase_a_clean"], r["phase_b_corrupt"], r["phase_c_recovery"]
                sh = pb.get("shielded_chunks", 0)
                lines.append(
                    f"| `{run_name}` | `{m_label}` | "
                    f"{pa['ppl']:.2f} (`{pa['mean_kappa']:.4f}` / `{pa['mean_lr_mult']:.2f}x`) | "
                    f"{pb['ppl']:.1f} (`{pb['mean_kappa']:.4f}` / `{pb['mean_lr_mult']:.2f}x` / `{sh}/2`) | "
                    f"**{r.get('phase_c_first_chunk_ppl', 0.0):.2f}** | "
                    f"**{pc['ppl']:.2f}** (`{pc['mean_kappa']:.4f}` / `{pc['mean_lr_mult']:.2f}x`) | "
                    f"{r['gen_rms_retention']:.3f} |"
                )
        lines.append("")

    # Section 3: Qualitative Before-vs-After Generation
    if report.get("qualitative_dsl"):
        lines.append("## Suite: Qualitative Unseen-DSL Online Adaptation (`adapt_prefix_and_generate`)")
        lines.append("")
        lines.append("Expected DSL contract symbols: `gauge_bind`, `SLOT_05`, `flux_emit`, `HolonResult`, `parallel_transport`, `OK_GAUGE`.")
        lines.append("")
        for run_name, run_gens in report["qualitative_dsl"].items():
            lines.append(f"### `{run_name}` (`{report['models'][run_name]['arch']}`)")
            for m_label, g in run_gens.items():
                lines.append(
                    f"- **`{m_label}`** | Keyword Hits: **{g['hits']}/{g['total_keywords']}** (`{g['matched']}`) | "
                    f"κ: `{g['info']['mean_kappa_before']:.5f} → {g['info']['mean_kappa_after']:.5f}`"
                )
                snippet = g["generated_text"].replace("\r\n", "\n").strip()
                lines.append("```python")
                lines.append(snippet[:600])
                lines.append("```")
            lines.append("")

    # Section 4: V5 Meta-TTT Learned Plasticity Summary (if evaluated)
    if report.get("meta_plasticity_summary"):
        lines.append("## V5 Bi-Level `MetaGaugePlasticity` Learned Controller Summary")
        lines.append("")
        for m_name, summ in report["meta_plasticity_summary"].items():
            lines.append(
                f"- **`{m_name}`**: `{summ.get('n_meta_params', 0)}` meta-params across `{summ.get('n_groups', 0)}` Layer×Role groups | "
                f"learned `w_wilson = {summ.get('wilson_w', 0.0):.4f}` | learned `anchor_rho = {summ.get('anchor_retention', 0.0):.4f}`"
            )
            lines.append(f"  - ID Role Gates (`|z|=0, ce=3.1`): `{summ.get('id_role_gates', {})}`")
            if "ood_dsl_role_gates" in summ:
                lines.append(f"  - OOD-DSL Role Gates (`|z|=2.2, ce=1.5`): `{summ.get('ood_dsl_role_gates', {})}`")
                lines.append(f"  - OOD-Prose Role Gates (`|z|=1.8, ce=4.3`): `{summ.get('ood_prose_role_gates', {})}`")
            elif "ood_role_gates" in summ:
                lines.append(f"  - OOD Role Gates (`|z|=2`): `{summ.get('ood_role_gates', {})}`")
            if "role_momenta" in summ:
                lines.append(f"  - Learned V6 Role Momenta (`β`): `{summ['role_momenta']}`")
            if "shield_frac" in summ:
                lines.append(
                    f"  - Learned V6 Friston Shield: `entropy_frac={summ['shield_frac']:.4f}`, `slope={summ.get('shield_slope', 2.5):.3f}`"
                )
            lines.append(f"  - Learned Per-Role Step Sizes (`η`): `{summ.get('role_etas', {})}`")
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 4. Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Holonomy-LM V4-Phase 1 Curvature-TTT Benchmark Suite")
    p.add_argument("--runs-dir", type=str, default="runs")
    p.add_argument("--ckpt-prefix", type=str, default="base_base_")
    p.add_argument("--ckpts", nargs="*", default=None, help="Explicit checkpoint paths (overrides --runs-dir discovery)")
    p.add_argument("--meta-ckpt", type=str, default=None, help="Optional V5 meta_ttt_latest.pt checkpoint for head-to-head Meta-TTT eval")
    p.add_argument("--data-dir", type=str, default=None, help="Pretrain data dir containing val.bin")
    p.add_argument("--wikitext-dir", type=str, default="data_cache/wikitext103_bpe")
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--inner-steps", type=int, default=1)
    p.add_argument("--curv-steps", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--curv-lr", type=float, default=2e-4)
    p.add_argument("--wilson-weight", type=float, default=0.05)
    p.add_argument("--norm-preserve-weight", type=float, default=0.5)
    p.add_argument("--anchor-weight", type=float, default=1e-2)
    p.add_argument("--anchor-decay", type=float, default=0.02)
    p.add_argument("--curv-lr-gain", type=float, default=0.55)
    p.add_argument("--num-val-docs", type=int, default=4)
    p.add_argument("--val-lengths", nargs="+", type=int, default=[4096, 8192])
    p.add_argument("--max-gen-tokens", type=int, default=120)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = p.parse_args()

    device = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)

    # Resolve checkpoints
    ckpt_entries: list[tuple[str, Path]] = []
    if args.ckpts:
        for cp in args.ckpts:
            path = Path(cp)
            ckpt_entries.append((path.parent.name, path))
    else:
        ckpt_entries = discover_checkpoints(Path(args.runs_dir), prefer_prefix=args.ckpt_prefix)

    if not ckpt_entries:
        raise FileNotFoundError(
            f"No checkpoints found under '{args.runs_dir}' (prefix='{args.ckpt_prefix}'). "
            "Pass --ckpts <path1> <path2> ... explicitly."
        )

    # Resolve validation shard
    val_bin = None
    candidates = [args.data_dir] if args.data_dir else [
        "data_cache/general_code_mix_600m_bpe",
        "data_cache/general_code_mix_bpe",
        "data_cache/wikitext103_bpe",
    ]
    for cand in candidates:
        if cand and (Path(cand) / "val.bin").is_file():
            val_bin = Path(cand) / "val.bin"
            break

    wiki_bin = Path(args.wikitext_dir) / "val.bin"
    if not wiki_bin.is_file() or (val_bin is not None and wiki_bin.resolve() == val_bin.resolve()):
        wiki_bin = None

    print("=" * 76)
    print(f"Holonomy-LM V4-Phase 1 Curvature-TTT Benchmark | device={device} | bf16={args.bf16}")
    print(f"  Checkpoints : {[f'{n} ({p})' for n, p in ckpt_entries]}")
    print(f"  Val shard   : {val_bin}")
    print(f"  Wiki OOD    : {wiki_bin}")
    print(f"  TTT config  : window={args.window_size}, steps={args.inner_steps}, lr={args.lr}, curv_gain={args.curv_lr_gain}")
    print("=" * 76)

    report: dict = {
        "device": str(device),
        "bf16": bool(args.bf16 and device.type == "cuda"),
        "window_size": args.window_size,
        "inner_steps": args.inner_steps,
        "lr": args.lr,
        "curv_lr": args.curv_lr,
        "models": {},
        "suites": {},
        "regime_shift": {},
        "qualitative_dsl": {},
        "meta_plasticity_summary": {},
    }

    # Pre-sample binary shards once so every model sees the EXACT same token sequences!
    shared_val_suites: dict[str, list[torch.Tensor]] = {}
    if val_bin is not None:
        for L in args.val_lengths:
            n_d = args.num_val_docs if L <= 4096 else max(2, args.num_val_docs // 2)
            seqs = sample_val_sequences(val_bin, seq_len=L, n_docs=n_d)
            if seqs:
                shared_val_suites[f"val_stream_L{L}"] = seqs
    if wiki_bin is not None:
        wseqs = sample_val_sequences(wiki_bin, seq_len=4096, n_docs=min(3, args.num_val_docs))
        if wseqs:
            shared_val_suites["wikitext103_ood_L4096"] = wseqs

    # Text-based OOD suites (tokenized using the checkpoint's exact tokenizer, ~4K tokens each!)
    dsl_text = build_novel_dsl_stream(n_modules=12)
    spec_text = build_symbolic_spec_stream(n_sections=16)
    qual_prompt, qual_gold, qual_keywords = build_qualitative_dsl_case()

    t_global = time.perf_counter()
    for run_name, ckpt_path in ckpt_entries:
        print(f"\n>>> Loading {run_name} from {ckpt_path} ...")
        model, tok = load_ckpt(ckpt_path, device)
        n_params = model.num_parameters()
        report["models"][run_name] = {
            "arch": model.cfg.arch,
            "params": n_params,
            "ckpt": str(ckpt_path),
            "tokenizer": tok.name,
        }
        print(f"    arch={model.cfg.arch} | params={n_params:,} | tokenizer={tok.name}")
        if (
            model.eq_block is not None
            and hasattr(model.eq_block, "kappa_ema_steps")
            and int(model.eq_block.kappa_ema_steps.item()) > 0
        ):
            mu_k = float(model.eq_block.kappa_ema_mean.item())
            sd_k = float(model.eq_block.kappa_ema_std.item())
            print(
                f"    eq_block pretrained upstream curvature prior: exp(mu)={math.exp(mu_k):.5f} "
                f"(mu_log={mu_k:.3f}, std_log={sd_k:.3f}, steps={int(model.eq_block.kappa_ema_steps.item())})"
            )
        if hasattr(model, "mera_ema_steps") and (model.mera_ema_steps > 0).any():
            m_str = ", ".join(
                f"Wc={sc}:exp={math.exp(float(model.mera_ema_mean[i])):.5f}(sd={float(model.mera_ema_std[i]):.3f})"
                for i, sc in enumerate(model.cfg.mera_scales)
                if int(model.mera_ema_steps[i]) > 0
            )
            print(f"    V4 MERA multi-scale curvature priors: {m_str}")

        # Build tokenized OOD streams for this tokenizer
        dsl_ids = torch.tensor(tok.encode(dsl_text), dtype=torch.long)
        spec_ids = torch.tensor(tok.encode(spec_text), dtype=torch.long)
        regime_ids, regime_meta = build_regime_shift_stream(tok, window_size=args.window_size)
        qual_prompt_ids = torch.tensor(tok.encode(qual_prompt), dtype=torch.long)

        all_suites: dict[str, list[torch.Tensor]] = dict(shared_val_suites)
        all_suites["ood_novel_dsl"] = [dsl_ids]
        all_suites["ood_symbolic_spec"] = [spec_ids]

        mode_list = modes_for_model(model, args)

        # 1 & 2. Run Streaming Suites
        for suite_name, seqs in all_suites.items():
            report["suites"].setdefault(suite_name, {})[run_name] = {}
            for m_label, ttt_cfg in mode_list:
                eng = CurvatureTTTEngine(model, ttt_cfg)
                doc_outs = [eng.evaluate_sequence(s, adapt_last_chunk=(ttt_cfg.mode == "curvature_only")) for s in seqs]
                agg = aggregate_doc_results(doc_outs)
                report["suites"][suite_name][run_name][m_label] = agg
                print(
                    f"    [{suite_name:22s} | {m_label:26s}] "
                    f"overall={agg['overall_ppl']:7.2f} | C1..N={agg['later_chunks_ppl']:7.2f} | "
                    f"last_half={agg['last_half_ppl']:7.2f} | kΔ={agg['kappa_change_pct']:+5.1f}% | "
                    f"norm_ret={agg['gen_rms_retention']:.3f} | lr×={agg['mean_lr_mult']:.2f} | "
                    f"ms={agg['eval_ms_per_chunk']:.1f}+{agg['adapt_ms_per_chunk']:.1f}"
                )

        # 3. Non-Stationary Regime Shift Suite
        report["regime_shift"][run_name] = {}
        for m_label, ttt_cfg in mode_list:
            eng = CurvatureTTTEngine(model, ttt_cfg)
            seq_res = eng.evaluate_sequence(regime_ids, adapt_last_chunk=False)
            ph = regime_phase_summary(seq_res, regime_meta)
            report["regime_shift"][run_name][m_label] = ph
            print(
                f"    [ood_regime_shift       | {m_label:26s}] "
                f"CleanA={ph['phase_a_clean']['ppl']:6.2f} (κ={ph['phase_a_clean']['mean_kappa']:.4f}, lr×={ph['phase_a_clean']['mean_lr_mult']:.2f}) -> "
                f"CorruptB={ph['phase_b_corrupt']['ppl']:7.1f} (κ={ph['phase_b_corrupt']['mean_kappa']:.4f}, lr×={ph['phase_b_corrupt']['mean_lr_mult']:.2f}, shield={ph['phase_b_corrupt']['shielded_chunks']}/2) -> "
                f"C6={ph['phase_c_first_chunk_ppl']:5.2f} / RecovC={ph['phase_c_recovery']['ppl']:6.2f}"
            )

        # 4. Qualitative Unseen-DSL Before-vs-After Generation
        report["qualitative_dsl"][run_name] = {}
        qual_modes = [
            (ml, tc)
            for ml, tc in mode_list
            if ml in ("frozen", "causal_lm_mixers", "holonomy_joint_mixers", "holonomy_joint_gauge_only")
        ]
        for m_label, ttt_cfg in qual_modes:
            eng = CurvatureTTTEngine(model, ttt_cfg)
            gen_ids, ginfo = eng.adapt_prefix_and_generate(
                qual_prompt_ids,
                max_new_tokens=args.max_gen_tokens,
                temperature=0.0,
                eos_token_id=tok.special.eos_id,
                repetition_penalty=1.08,
            )
            gen_text = tok.decode(gen_ids[0, qual_prompt_ids.shape[0] :].tolist())
            matched = [kw for kw in qual_keywords if kw in gen_text]
            report["qualitative_dsl"][run_name][m_label] = {
                "hits": len(matched),
                "total_keywords": len(qual_keywords),
                "matched": matched,
                "info": ginfo,
                "generated_text": gen_text,
            }
            print(f"    [qual_dsl_gen           | {m_label:26s}] hits={len(matched)}/{len(qual_keywords)} ({matched})")

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Optional Bi-Level Meta-Curvature-TTT Checkpoint Evaluation (head-to-head on EXACT same suites!)
    if args.meta_ckpt and Path(args.meta_ckpt).is_file():
        m_path = Path(args.meta_ckpt)
        m_model, m_plast, m_cfg, m_tok, m_summ = load_meta_ckpt(m_path, device)
        ctrl_tag = "v6ctrl" if m_cfg.use_momentum else "v5ctrl"
        meta_run_name = f"meta_{ctrl_tag}_{m_path.parent.name}"
        print(f"\n>>> Loading Meta-TTT checkpoint {meta_run_name} from {m_path} ...")
        m_cfg.chunk_size = args.window_size
        m_cfg.bf16 = bool(args.bf16 and device.type == "cuda")
        report["models"][meta_run_name] = {
            "arch": m_model.cfg.arch,
            "params": m_model.num_parameters(),
            "ckpt": str(m_path),
            "tokenizer": m_tok.name,
            "controller_version": ctrl_tag,
            "meta_config": m_cfg.to_dict(),
        }
        report["meta_plasticity_summary"][meta_run_name] = m_summ
        print(
            f"    arch={m_model.cfg.arch} | params={m_model.num_parameters():,} | "
            f"meta_params={m_summ['n_meta_params']} | w_W={m_summ['wilson_w']:.4f} | ρ={m_summ['anchor_retention']:.4f}"
        )

        m_dsl_ids = torch.tensor(m_tok.encode(dsl_text), dtype=torch.long)
        m_spec_ids = torch.tensor(m_tok.encode(spec_text), dtype=torch.long)
        m_regime_ids, m_regime_meta = build_regime_shift_stream(m_tok, window_size=args.window_size)
        m_qual_ids = torch.tensor(m_tok.encode(qual_prompt), dtype=torch.long)

        m_suites: dict[str, list[torch.Tensor]] = dict(shared_val_suites)
        m_suites["ood_novel_dsl"] = [m_dsl_ids]
        m_suites["ood_symbolic_spec"] = [m_spec_ids]

        frz_cfg = TTTConfig(mode="frozen", param_scope="all_mixers", window_size=args.window_size, bf16=args.bf16)
        frz_eng = CurvatureTTTEngine(m_model, frz_cfg)
        meta_eng = MetaCurvatureTTTEngine(m_model, m_plast, m_cfg)

        for suite_name, seqs in m_suites.items():
            report["suites"].setdefault(suite_name, {})[meta_run_name] = {}
            for m_label, eng_obj in (("frozen", frz_eng), ("meta_curvature_ttt", meta_eng)):
                doc_outs = [eng_obj.evaluate_sequence(s, adapt_last_chunk=False) for s in seqs]
                agg = aggregate_doc_results(doc_outs)
                report["suites"][suite_name][meta_run_name][m_label] = agg
                print(
                    f"    [{suite_name:22s} | {m_label:26s}] "
                    f"overall={agg['overall_ppl']:7.2f} | C1..N={agg['later_chunks_ppl']:7.2f} | "
                    f"last_half={agg['last_half_ppl']:7.2f} | kΔ={agg['kappa_change_pct']:+5.1f}% | "
                    f"norm_ret={agg['gen_rms_retention']:.3f} | lr×={agg['mean_lr_mult']:.2f} | "
                    f"ms={agg['eval_ms_per_chunk']:.1f}+{agg['adapt_ms_per_chunk']:.1f}"
                )

        report["regime_shift"][meta_run_name] = {}
        for m_label, eng_obj in (("frozen", frz_eng), ("meta_curvature_ttt", meta_eng)):
            seq_res = eng_obj.evaluate_sequence(m_regime_ids, adapt_last_chunk=False)
            ph = regime_phase_summary(seq_res, m_regime_meta)
            report["regime_shift"][meta_run_name][m_label] = ph
            print(
                f"    [ood_regime_shift       | {m_label:26s}] "
                f"CleanA={ph['phase_a_clean']['ppl']:6.2f} (κ={ph['phase_a_clean']['mean_kappa']:.4f}, lr×={ph['phase_a_clean']['mean_lr_mult']:.2f}) -> "
                f"CorruptB={ph['phase_b_corrupt']['ppl']:7.1f} (κ={ph['phase_b_corrupt']['mean_kappa']:.4f}, lr×={ph['phase_b_corrupt']['mean_lr_mult']:.2f}, shield={ph['phase_b_corrupt']['shielded_chunks']}/2) -> "
                f"C6={ph['phase_c_first_chunk_ppl']:5.2f} / RecovC={ph['phase_c_recovery']['ppl']:6.2f}"
            )

        report["qualitative_dsl"][meta_run_name] = {}
        for m_label, eng_obj in (("frozen", frz_eng), ("meta_curvature_ttt", meta_eng)):
            gen_ids, ginfo = eng_obj.adapt_prefix_and_generate(
                m_qual_ids,
                max_new_tokens=args.max_gen_tokens,
                temperature=0.0,
                eos_token_id=m_tok.special.eos_id,
                repetition_penalty=1.08,
            )
            gen_text = m_tok.decode(gen_ids[0, m_qual_ids.shape[0] :].tolist())
            matched = [kw for kw in qual_keywords if kw in gen_text]
            report["qualitative_dsl"][meta_run_name][m_label] = {
                "hits": len(matched),
                "total_keywords": len(qual_keywords),
                "matched": matched,
                "info": ginfo,
                "generated_text": gen_text,
            }
            print(f"    [qual_dsl_gen           | {m_label:26s}] hits={len(matched)}/{len(qual_keywords)} ({matched})")

        del m_model, m_plast
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eval_curvature_ttt.json"
    md_path = out_dir / "CURVATURE_TTT.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    elapsed = time.perf_counter() - t_global
    print("\n" + "=" * 76)
    print(f"[DONE in {elapsed:.1f}s] Saved JSON -> {json_path.resolve()}")
    print(f"[DONE in {elapsed:.1f}s] Saved Markdown -> {md_path.resolve()}")
    print("=" * 76)


if __name__ == "__main__":
    main()

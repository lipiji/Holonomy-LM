"""Holonomy-LM V5.1 Pillar B: Bi-Level Meta-Curvature-TTT Post-Training ("The Living Manifold").

Takes ANY trained HolonomyLM checkpoint (e.g., existing 135M V4.7 `runs/base_base_holonomy_full/base_latest.pt`
OR future 350M V5 checkpoints!) and meta-trains `MetaGaugePlasticity` (~230 params) with:
  - Default `base_lr = 0.0` (Zero-Drift Pure Meta-Plasticity!):
      * 0.00 base PPL drift (keeps V4.7's #1 frozen weights 100% intact & blocks synthetic template leakage!)
      * Base manifold never memorizes procedural OOD generators -> true OOD curvature/surprise contrast!
      * Only ~230 meta-params updated -> 4x faster training (~12-15 min on 4x3090 for 300 steps)!
  - Optional `--base-lr 5e-6` if gentle FO-MAML base co-adaptation is desired.

Zero Test-Set Contamination 5-Way Curriculum (100% disjoint from `val.bin`, WikiText, and eval suites!):
  - 50% Clean intra-document `train.bin` episodes (avoids `<eos>` doc breaks -> crisp ID continuity)
  - 10% Unfiltered `train.bin` episodes (natural cross-document calm)
  - 15% Procedural Random-Grammar Unseen DSL Episodes (fresh identifiers & syntax per call)
  - 10% Procedural Random Symbolic Protocol Episodes (fresh operators & rules per call)
  - 10% Procedural Unseen Technical Prose Domain-Shift Episodes (invented subfield terminology & units)
  -  5% Corrupt-Burst Resilience Episodes (Clean S0 -> Shuffled Noise S1 -> Clean Continuation Q)

Usage:
  # Fast 4-GPU DDP (~12-15 min on 4xRTX 3090 directly on existing 135M V4.7 checkpoint!):
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 scripts/train_meta_ttt.py \
      --base-ckpt runs/base_base_holonomy_full/base_latest.pt \
      --data-dir data_cache/general_code_mix_600m_bpe \
      --steps 300 --bf16 --out-dir runs/meta_ttt_base_holonomy_full
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.tokenizer import HolonomyTokenizer
from holonomy_lm.meta_ttt import MetaGaugePlasticity, MetaTTTConfig, MetaTTTModule
from holonomy_lm.models import HolonomyLM, ModelConfig


# ---------------------------------------------------------------------------
# 1. Zero-Contamination 5-Way Procedural + Real Meta-Episode Sampler
# ---------------------------------------------------------------------------

_PREFIX_SYLLABLES = (
    "kestrel", "quasar", "cobalt", "beryl", "onyx", "prism", "velvet", "cipher",
    "lattice", "vector", "meridian", "nexus", "pylon", "stratum", "vertex", "calyx",
    "solstice", "aurora", "helix", "quartz", "sable", "zenith", "topaz", "amber",
)
_VERB_STEMS = (
    "route", "seal", "digest", "dispatch", "verify", "commit", "mux", "splice",
    "align", "sample", "ledger", "stamp", "probe", "marshal", "stitch", "pack",
)
_NOUN_STEMS = (
    "frame", "cell", "ledger", "packet", "ticket", "glyph", "token", "stripe",
    "channel", "beacon", "record", "slice", "bucket", "window", "bundle", "pulse",
)
_UNITS = ("mV/K", "pT/cm", "nJ/mol", "kPa/s", "uS/m", "mrad/Hz", "dB/oct", "fF/um")


def _rand_ident(rng: random.Random) -> str:
    return f"{rng.choice(_PREFIX_SYLLABLES)}_{rng.choice(_NOUN_STEMS)}"


def generate_random_dsl_episode(rng: random.Random, min_chars: int = 4200) -> str:
    """Procedural unseen DSL episode with brand-new syntax, decorators, return struct & error enums per call."""
    pkg = _rand_ident(rng)
    dec_name = f"{rng.choice(_PREFIX_SYLLABLES)}_{rng.choice(_VERB_STEMS)}"
    bind_fn = f"{rng.choice(_VERB_STEMS)}_{rng.choice(_NOUN_STEMS)}"
    emit_fn = f"emit_{rng.choice(_NOUN_STEMS)}"
    res_cls = "".join(w.capitalize() for w in _rand_ident(rng).split("_")) + "Reply"
    ok_tag = f"OK_{rng.choice(_PREFIX_SYLLABLES).upper()}"
    err_pref = f"ERR_{rng.choice(_PREFIX_SYLLABLES).upper()}"
    errs = [f"{err_pref}_LOW", f"{err_pref}_HIGH", f"{err_pref}_SKEW"]
    modes = [f"LANE_{chr(65 + i)}" for i in range(4)]
    fields = [f"{rng.choice(_NOUN_STEMS)}_{k}" for k in ("rate", "depth", "load", "drift", "temp", "skew")]

    parts = [
        f"# Procedural DSL Spec: {pkg.upper()} Runtime Pipeline\n"
        f"from {pkg} import {dec_name}, {bind_fn}, {emit_fn}, {res_cls}\n"
        f"from {pkg}.codes import {', '.join(errs)}\n\n"
    ]
    idx = 1
    while sum(len(p) for p in parts) < min_chars:
        m = modes[idx % len(modes)]
        f1 = fields[idx % len(fields)]
        f2 = fields[(idx + 2) % len(fields)]
        er = errs[idx % len(errs)]
        lim = round(0.15 + 0.03 * (idx % 11), 2)
        deg = 1 + (idx % 4)
        parts.append(
            f"@{dec_name}(lane='{m}', degree={deg}, node={idx:02d})\n"
            f"def worker_{idx:02d}(env, msg):\n"
            f"    \"\"\"Node {idx:02d}: merge {f1} with {f2} on {m}.\"\"\"\n"
            f"    ctx = {bind_fn}(env, key='KEY_{idx:02d}', lhs='{f1}', rhs='{f2}')\n"
            f"    if ctx.residual > {lim:.2f}:\n"
            f"        {emit_fn}(ctx.uid, label='WARN_{idx:02d}', status={er}, mag=ctx.residual)\n"
            f"        return {res_cls}(code={er}, uid=ctx.uid, digest=ctx.sha8)\n"
            f"    cur = ctx.transform(degree={deg}, unitary=True)\n"
            f"    val = cur.read('{f1}') + 0.5 * cur.read('{f2}')\n"
            f"    {emit_fn}(ctx.uid, label='NODE_{idx:02d}_DONE', status='{ok_tag}', mag=val)\n"
            f"    return {res_cls}(code='{ok_tag}', uid=ctx.uid, digest=cur.sha8)\n\n"
        )
        idx += 1
    return "".join(parts)


def generate_random_protocol_episode(rng: random.Random, min_chars: int = 4200) -> str:
    """Procedural unseen symbolic protocol / state-rule episode (100% disjoint from eval benchmarks)."""
    proto = f"{rng.choice(_PREFIX_SYLLABLES).upper()}-{rng.randint(10, 99)}"
    op_fn = f"{rng.choice(_VERB_STEMS).upper()}_COMBINE"
    chk_fn = f"UNIT_{rng.choice(_NOUN_STEMS).upper()}"
    pass_tok = f"ACCEPT_{rng.choice(_PREFIX_SYLLABLES).upper()}"
    fail_tok = f"REJECT_{rng.choice(_PREFIX_SYLLABLES).upper()}"
    act_ops = [f"OP_{rng.choice(_VERB_STEMS).upper()}_{i}" for i in range(4)]
    zones = [f"ZONE_{rng.choice(_PREFIX_SYLLABLES).upper()}_{i}" for i in range(4)]

    parts = [
        f"STANDARD {proto}: SYMBOLIC TRANSITION LEDGER\n"
        f"Rules: {op_fn}(x, y) composes actions; {chk_fn}(s) == 1.00; OUTCOME ::= {pass_tok} | {fail_tok}.\n\n"
    ]
    k = 1
    while sum(len(p) for p in parts) < min_chars:
        o1, o2 = act_ops[k % 4], act_ops[(k + 1) % 4]
        zn = zones[k % 4]
        thr = round(0.02 + 0.005 * (k % 8), 3)
        tag = (k * 41 + 13) % 887
        parts.append(
            f"BLOCK {k:02d} | EPOCH={k:03d} | {zn}\n"
            f"  STEP_{k:02d}.A : M_fine = {op_fn}({o1}, {o2}) on register[{k:02d}].\n"
            f"  STEP_{k:02d}.B : M_coarse = SUMMARY({zn}, span=32, epoch={k:03d}).\n"
            f"  GUARD     : {chk_fn}(M_fine) == 1.00 AND {chk_fn}(M_coarse) == 1.00.\n"
            f"  RESIDUAL  : DELTA[{k:03d}] = 1.0 - INNER(M_coarse, M_fine).\n"
            f"  DECISION  : IF DELTA[{k:03d}] <= {thr:.3f} THEN OUTCOME = {pass_tok} (TAG={tag:03d})\n"
            f"              ELSE OUTCOME = {fail_tok} -> RETRY_LOOP(iters=3, zone={zn}).\n\n"
        )
        k += 1
    return "".join(parts)


def generate_random_domain_prose_episode(rng: random.Random, min_chars: int = 4600) -> str:
    """Procedural unseen technical prose domain-shift episode (novel domain vocabulary, acronyms & citations).

    Teaches Meta-TTT to adapt rapidly on unseen prose domains (e.g. WikiText / niche scientific monographs)
    without ever touching any evaluation corpus!
    """
    field = f"{rng.choice(_PREFIX_SYLLABLES).capitalize()}-{rng.choice(_NOUN_STEMS).capitalize()} Metrology"
    acro = (rng.choice(_PREFIX_SYLLABLES)[:2] + rng.choice(_NOUN_STEMS)[:2]).upper()
    phenom = f"{rng.choice(_PREFIX_SYLLABLES)}ic {rng.choice(_NOUN_STEMS)} coupling"
    mineral = f"{rng.choice(_PREFIX_SYLLABLES)}ite-{rng.randint(2, 9)}"
    inst = f"{rng.choice(_PREFIX_SYLLABLES).capitalize()} Observatory"
    author = f"{rng.choice(_PREFIX_SYLLABLES).capitalize()}son"
    unit = rng.choice(_UNITS)
    regions = [f"{rng.choice(_PREFIX_SYLLABLES).capitalize()} Basin" for _ in range(4)]

    parts = [
        f"= {field} ({acro}) =\n\n"
        f"{field} ({acro}) is the empirical study of {phenom} within layered {mineral} substrates. "
        f"First cataloged at the {inst} by {author} in {rng.randint(1962, 2018)}, {acro} measurements "
        f"are reported in standardized {unit} intervals across regional survey transects.\n\n"
    ]
    sec = 1
    while sum(len(p) for p in parts) < min_chars:
        reg = regions[sec % len(regions)]
        yr = 1985 + (sec * 3) % 39
        val = round(1.4 + 0.37 * ((sec * 5) % 19), 2)
        err = round(0.04 + 0.01 * (sec % 5), 2)
        parts.append(
            f"== Survey {sec}: {reg} ({yr}) ==\n"
            f"During the {yr} campaign across the {reg}, teams from the {inst} recorded a mean {acro} "
            f"response of {val} +/- {err} {unit} along primary {mineral} outcrops. Unlike earlier {author} "
            f"baselines, elevated {phenom} persisted under low-pressure annealing, suggesting that {acro} "
            f"hysteresis tracks subsurface {mineral} grain boundaries rather than ambient humidity. "
            f"Subsequent cross-checks in the {regions[(sec + 1) % len(regions)]} confirmed that calibrated "
            f"{acro} probes reduce cross-transect variance whenever {phenom} exceeds {val * 0.8:.2f} {unit}.\n\n"
        )
        sec += 1
    return "".join(parts)


class MixedMetaEpisodeSampler:
    """Zero-contamination 5-way episode generator drawing from `train.bin` ONLY + procedural domains."""

    def __init__(
        self,
        train_bin: Path | None,
        tokenizer: HolonomyTokenizer,
        episode_len: int,
        chunk_size: int,
        seed: int = 2026,
    ) -> None:
        self.tok = tokenizer
        self.eos_id = int(tokenizer.special.eos_id)
        self.episode_len = episode_len
        self.chunk_size = chunk_size
        self.rng = random.Random(seed)
        self.arr = None
        if train_bin is not None and train_bin.is_file():
            meta_p = train_bin.parent / "meta.json"
            dtype_str = "uint16"
            if meta_p.is_file():
                dtype_str = json.loads(meta_p.read_text(encoding="utf-8")).get("dtype", "uint16")
            np_dtype = np.uint16 if dtype_str == "uint16" else np.uint32
            self.arr = np.memmap(train_bin, dtype=np_dtype, mode="r")
            assert len(self.arr) > episode_len + 16, f"train.bin too small ({len(self.arr)}) for L={episode_len}"

    def _sample_real_seq(self, avoid_eos: bool = True) -> list[int]:
        assert self.arr is not None
        hi = int(self.arr.shape[0]) - self.episode_len - 1
        best: list[int] = []
        tries = 8 if avoid_eos else 1
        for _ in range(tries):
            st = self.rng.randint(0, hi)
            seq = np.array(self.arr[st : st + self.episode_len], dtype=np.int64).tolist()
            best = seq
            if (not avoid_eos) or (self.eos_id not in seq):
                return seq
        return best

    def _sample_one(self) -> list[int]:
        u = self.rng.random()
        if self.arr is not None and u < 0.50:
            return self._sample_real_seq(avoid_eos=True)
        if self.arr is not None and u < 0.60:
            return self._sample_real_seq(avoid_eos=False)
        if u < 0.75 or (self.arr is None and u < 0.40):
            ids = self.tok.encode(generate_random_dsl_episode(self.rng))
            while len(ids) < self.episode_len:
                ids.extend(ids)
            return ids[: self.episode_len]
        if u < 0.85 or (self.arr is None and u < 0.65):
            ids = self.tok.encode(generate_random_protocol_episode(self.rng))
            while len(ids) < self.episode_len:
                ids.extend(ids)
            return ids[: self.episode_len]
        if u < 0.95 or (self.arr is None and u < 0.90):
            ids = self.tok.encode(generate_random_domain_prose_episode(self.rng))
            while len(ids) < self.episode_len:
                ids.extend(ids)
            return ids[: self.episode_len]
        # 5% Corrupt-Burst Resilience Episode: Clean S0 -> Shuffled S1 -> Clean Q continuation!
        base_seq = (
            self._sample_real_seq(avoid_eos=True)
            if self.arr is not None
            else self.tok.encode(generate_random_domain_prose_episode(self.rng))
        )
        while len(base_seq) < self.episode_len:
            base_seq.extend(base_seq)
        base_seq = list(base_seq[: self.episode_len])
        c = self.chunk_size
        if len(base_seq) >= 3 * c:
            mid = list(base_seq[c : 2 * c])
            self.rng.shuffle(mid)
            base_seq[c : 2 * c] = mid
        return base_seq

    def sample_batch(self, batch_size: int, device: torch.device) -> torch.Tensor:
        rows = [self._sample_one() for _ in range(batch_size)]
        return torch.tensor(rows, dtype=torch.long, device=device)


# ---------------------------------------------------------------------------
# 2. DDP-Safe Bi-Level Meta-Training Loop
# ---------------------------------------------------------------------------

def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            try:
                dist.init_process_group(backend="nccl", device_id=device)
            except TypeError:
                dist.init_process_group(backend="nccl")
        else:
            dist.init_process_group(backend="gloo")
            device = torch.device("cpu")
        return rank, world_size, local_rank, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
    return 0, 1, 0, device


def main() -> None:
    p = argparse.ArgumentParser(description="Holonomy-LM V5.1 Bi-Level Meta-Curvature-TTT Post-Trainer")
    p.add_argument("--base-ckpt", type=str, required=True, help="Pretrained HolonomyLM checkpoint path")
    p.add_argument("--data-dir", type=str, default=None, help="Pretrain data dir containing train.bin")
    p.add_argument("--out-dir", type=str, default="runs/meta_ttt_holonomy")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=1, help="Episodes per GPU per micro-step")
    p.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps across episodes")
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--n-support-chunks", type=int, default=2)
    p.add_argument(
        "--param-scope",
        type=str,
        default="all_mixers",
        choices=["all_mixers", "gauge_only", "gauge_and_proj", "connection_only"],
    )
    p.add_argument(
        "--base-lr",
        type=float,
        default=0.0,
        help="V5.1 default 0.0 = Zero-Drift Pure Meta-Plasticity (keeps pretrained base PPL 100% untouched!)",
    )
    p.add_argument("--meta-lr", type=float, default=5e-3, help="Outer LR on MetaGaugePlasticity controller (~230 params)")
    p.add_argument("--init-inner-lr", type=float, default=4e-4)
    p.add_argument("--base-ce-weight", type=float, default=0.25)
    p.add_argument(
        "--outer-wilson-weight",
        type=float,
        default=0.0,
        help="V6.1 default 0.0 = pure prequential CE outer objective (no outer Wilson reward confound!)",
    )
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    rank, world_size, _, device = setup_distributed()
    is_main = rank == 0

    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["config"])
    model_cfg.use_checkpoint = False
    model = HolonomyLM(model_cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    tok_meta = ckpt.get("tokenizer_meta", {"byte_level": False})
    tok = HolonomyTokenizer.from_meta(tok_meta)

    # Freeze pretrained MERA macro oracle (and entire base manifold when base_lr == 0.0 for ZERO drift!)
    for name, param in model.named_parameters():
        if args.base_lr <= 0.0 or ".mixer.macro_down." in name or ".mixer.macro_up." in name:
            param.requires_grad_(False)
        else:
            param.requires_grad_(True)

    meta_cfg = MetaTTTConfig(
        chunk_size=args.chunk_size,
        n_support_chunks=args.n_support_chunks,
        param_scope=args.param_scope,  # type: ignore[arg-type]
        base_inner_lr=args.init_inner_lr,
        base_ce_weight=args.base_ce_weight,
        outer_wilson_weight=args.outer_wilson_weight,
        bf16=bool(args.bf16 and device.type == "cuda"),
    )
    plasticity = MetaGaugePlasticity(model, meta_cfg).to(device)
    wrapper = MetaTTTModule(model, plasticity, meta_cfg).to(device)

    # Resolve train.bin ONLY (strict zero test-set contamination!)
    train_bin = None
    cands = [args.data_dir] if args.data_dir else [
        "data_cache/general_code_mix_2b_bpe",
        "data_cache/general_code_mix_600m_bpe",
        "data_cache/general_code_mix_bpe",
    ]
    for c in cands:
        if c and (Path(c) / "train.bin").is_file():
            train_bin = Path(c) / "train.bin"
            break

    ep_len = (meta_cfg.n_support_chunks + 1) * meta_cfg.chunk_size
    sampler = MixedMetaEpisodeSampler(
        train_bin=train_bin,
        tokenizer=tok,
        episode_len=ep_len,
        chunk_size=meta_cfg.chunk_size,
        seed=args.seed + 97 * rank,
    )

    if world_size > 1:
        ddp_wrapper = DDP(wrapper, find_unused_parameters=(args.base_lr > 0.0))
    else:
        ddp_wrapper = wrapper

    param_groups = [{"params": list(plasticity.parameters()), "lr": args.meta_lr, "weight_decay": 0.0}]
    if args.base_lr > 0.0:
        base_train_params = [p for p in model.parameters() if p.requires_grad]
        param_groups.append({"params": base_train_params, "lr": args.base_lr, "weight_decay": 0.01})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    if is_main:
        mode_str = "PURE ZERO-DRIFT META-PLASTICITY (base_lr=0)" if args.base_lr <= 0.0 else f"FO-MAML CO-ADAPT (base_lr={args.base_lr})"
        print("=" * 80)
        print(f"Holonomy-LM V5.1 Bi-Level Meta-Curvature-TTT | {mode_str} | world_size={world_size} | {device}")
        print(f"  Base ckpt    : {args.base_ckpt} ({model_cfg.arch}, {sum(p.numel() for p in model.parameters()):,} base params)")
        print(f"  Meta params  : {sum(p.numel() for p in plasticity.parameters()):,} ({plasticity.n_groups} LayerxRole groups, feat_dim={meta_cfg.feature_dim})")
        print(f"  Train shard  : {train_bin} (50% intra-doc + 10% raw + 15% DSL + 10% proto + 10% prose-OOD + 5% corrupt)")
        print(f"  Episode      : {meta_cfg.n_support_chunks}x{meta_cfg.chunk_size} support -> {meta_cfg.chunk_size} query (L={ep_len}) | surprise_damp={meta_cfg.surprise_damping}")
        print(f"  Schedule     : steps={args.steps} | bs={args.batch_size} x accum={args.grad_accum} x {world_size} GPUs | meta_lr={args.meta_lr} | init_eta={args.init_inner_lr}")
        print("=" * 80)

    t0 = time.perf_counter()
    warmup = max(15, args.steps // 15)
    history: list[dict] = []

    for step in range(1, args.steps + 1):
        if step <= warmup:
            mult = step / float(warmup)
        else:
            prog = (step - warmup) / float(max(args.steps - warmup, 1))
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.meta_lr * mult
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = args.base_lr * mult

        opt.zero_grad(set_to_none=True)
        acc_qry_ce = 0.0
        acc_qry_ce_m0 = 0.0
        acc_frz_ce = 0.0
        acc_sup_ce = 0.0
        acc_eta = 0.0
        acc_gate = 0.0
        do_log = (step == 1) or (step % args.log_every == 0) or (step == args.steps)

        for micro in range(args.grad_accum):
            ep_batch = sampler.sample_batch(args.batch_size, device)
            is_last = micro == args.grad_accum - 1
            sync_ctx = ddp_wrapper.no_sync() if (world_size > 1 and not is_last) else torch.enable_grad()
            with sync_ctx:
                out = ddp_wrapper(ep_batch, measure_frozen_baseline=(do_log and is_main and micro == 0))
                loss = out["loss"] / float(args.grad_accum)
                loss.backward()

            acc_qry_ce += out["ce_qry"] / float(args.grad_accum)
            if micro == 0:
                acc_qry_ce_m0 = out["ce_qry"]
            acc_sup_ce += out["ce_sup0"] / float(args.grad_accum)
            acc_eta += out["mean_eff_eta"] / float(args.grad_accum)
            acc_gate += out["mean_role_gate"] / float(args.grad_accum)
            if out["ce_qry_frozen"] is not None:
                acc_frz_ce = out["ce_qry_frozen"]

        torch.nn.utils.clip_grad_norm_([p for p in wrapper.parameters() if p.requires_grad], 1.0)
        opt.step()

        if do_log and is_main:
            dt = time.perf_counter() - t0
            ppl_q = math.exp(min(acc_qry_ce, 20.0))
            ppl_q_m0 = math.exp(min(acc_qry_ce_m0, 20.0))
            ppl_s = math.exp(min(acc_sup_ce, 20.0))
            ppl_f = math.exp(min(acc_frz_ce, 20.0)) if acc_frz_ce > 0 else float("nan")
            gain_pct = 100.0 * (ppl_q_m0 - ppl_f) / max(ppl_f, 1e-6) if acc_frz_ce > 0 else 0.0
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            rm_t = plasticity.role_momenta()
            mom_mean = round(float(rm_t.mean().item()), 3) if rm_t is not None else 0.0
            rec = {
                "step": step,
                "qry_ppl_meta": round(ppl_q, 3),
                "qry_ppl_meta_m0": round(ppl_q_m0, 3),
                "qry_ppl_frozen_m0": round(ppl_f, 3) if acc_frz_ce > 0 else None,
                "meta_gain_pct": round(gain_pct, 2),
                "sup0_ppl": round(ppl_s, 3),
                "mean_eta": round(acc_eta, 6),
                "mean_role_gate": round(acc_gate, 3),
                "mean_momentum": mom_mean,
                "wilson_w": round(float(plasticity.wilson_weight().item()), 5),
                "anchor_rho": round(float(plasticity.anchor_retention().item()), 5),
                "elapsed_s": round(dt, 1),
                "vram_mb": round(vram_mb, 1),
            }
            history.append(rec)
            print(
                f"  [Meta-TTT V6] step {step:4d}/{args.steps} | "
                f"qry_ppl={ppl_q:6.2f} (m0={ppl_q_m0:6.2f} vs frz={ppl_f:6.2f}, Δ={gain_pct:+5.1f}%) | "
                f"sup0={ppl_s:6.2f} | η={acc_eta:.5f} | β={mom_mean:.2f} | gate={acc_gate:.2f}x | "
                f"w_W={rec['wilson_w']:.4f} | ρ={rec['anchor_rho']:.4f} | VRAM={vram_mb:6.0f}MB | {dt:5.1f}s",
                flush=True,
            )

    if is_main:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = plasticity.summarize()
        ckpt_out = {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "plasticity": {k: v.detach().cpu() for k, v in plasticity.state_dict().items()},
            "config": model_cfg.to_dict(),
            "meta_config": meta_cfg.to_dict(),
            "tokenizer_meta": tok_meta,
            "base_ckpt_source": str(args.base_ckpt),
            "plasticity_summary": summary,
            "history": history,
        }
        ckpt_path = out_dir / "meta_ttt_latest.pt"
        torch.save(ckpt_out, ckpt_path)
        (out_dir / "meta_ttt_summary.json").write_text(
            json.dumps({"plasticity_summary": summary, "history": history}, indent=2),
            encoding="utf-8",
        )
        print("\n" + "=" * 80)
        print(f"[DONE] Saved V5.1 Meta-TTT checkpoint -> {ckpt_path.resolve()}")
        print(f"Learned MetaGaugePlasticity Summary:\n{json.dumps(summary, indent=2)}")
        print("=" * 80)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

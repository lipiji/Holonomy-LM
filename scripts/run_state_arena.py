"""5-Way Algorithmic & Code State-Tracking Arena:
Compares holonomy_full, holonomy_pure, deltanet, mamba_ssm, and llama_rope
on var_exec, dyck_scope, s5_lm, and mqar_overwrite with extreme OOD length extrapolation.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from holonomy_lm.models import build_model


class VarExecTask:
    name = "var_exec"
    vocab_size = 24
    VAL_BASE, REG_BASE = 0, 8
    OP_SET, OP_SWAP, OP_ROT, OP_ADD, OP_QRY, BOS = 12, 13, 14, 15, 16, 17

    def default_lengths(self):
        return 24, [24, 64, 128, 256]

    def sample_batch(self, batch_size: int, n_ops: int, rng: random.Random, device: torch.device):
        seq_len = 1 + 3 * n_ops
        inp = torch.full((batch_size, seq_len), self.BOS, dtype=torch.long)
        tgt = torch.full((batch_size, seq_len), -100, dtype=torch.long)
        for b in range(batch_size):
            regs = [0, 0, 0, 0]
            pos = 1
            for step in range(n_ops):
                if step < 4:
                    r, v = step, rng.randrange(8)
                    regs[r] = v
                    inp[b, pos : pos + 3] = torch.tensor([self.OP_SET, self.REG_BASE + r, self.VAL_BASE + v])
                elif step == n_ops - 1 or (step > 4 and step % 6 == 0):
                    r = rng.randrange(4)
                    ans = regs[r]
                    inp[b, pos : pos + 3] = torch.tensor([self.OP_QRY, self.REG_BASE + r, self.VAL_BASE + ans])
                    tgt[b, pos + 1] = self.VAL_BASE + ans
                else:
                    c = rng.random()
                    if c < 0.25:
                        r, v = rng.randrange(4), rng.randrange(8)
                        regs[r] = v
                        inp[b, pos : pos + 3] = torch.tensor([self.OP_SET, self.REG_BASE + r, self.VAL_BASE + v])
                    elif c < 0.55:
                        r1, r2 = rng.sample(range(4), 2)
                        regs[r1], regs[r2] = regs[r2], regs[r1]
                        inp[b, pos : pos + 3] = torch.tensor([self.OP_SWAP, self.REG_BASE + r1, self.REG_BASE + r2])
                    elif c < 0.80:
                        r1 = rng.randrange(4)
                        r2, r3 = (r1 + 1) % 4, (r1 + 2) % 4
                        regs[r1], regs[r2], regs[r3] = regs[r2], regs[r3], regs[r1]
                        inp[b, pos : pos + 3] = torch.tensor([self.OP_ROT, self.REG_BASE + r1, self.REG_BASE + r2])
                    else:
                        r1, r2 = rng.sample(range(4), 2)
                        regs[r1] = (regs[r1] + regs[r2]) % 8
                        inp[b, pos : pos + 3] = torch.tensor([self.OP_ADD, self.REG_BASE + r1, self.REG_BASE + r2])
                pos += 3
        return inp.to(device), tgt.to(device)


class DyckScopeTask:
    name = "dyck_scope"
    vocab_size = 16

    def default_lengths(self):
        return 48, [48, 128, 256, 512]

    def sample_batch(self, batch_size: int, seq_len: int, rng: random.Random, device: torch.device):
        inp = torch.zeros((batch_size, seq_len), dtype=torch.long)
        tgt = torch.full((batch_size, seq_len), -100, dtype=torch.long)
        for b in range(batch_size):
            stack = []
            for t in range(seq_len):
                can_close = False if not stack else (True if len(stack) >= 8 else rng.random() < 0.45)
                if can_close:
                    btype = stack.pop()
                    tok = 4 + btype
                else:
                    btype = rng.randrange(4)
                    stack.append(btype)
                    tok = btype
                inp[b, t] = tok
                tgt[b, t] = stack[-1] if stack else 4
        return inp.to(device), tgt.to(device)


class S5CausalLMTask:
    name = "s5_lm"
    vocab_size = 136

    def __init__(self, seed: int = 42) -> None:
        rng = random.Random(seed)
        perms = list(itertools.permutations(range(5)))
        order = list(range(len(perms)))
        rng.shuffle(order)
        p2i = {p: order[i] for i, p in enumerate(perms)}
        i2p = {v: k for k, v in p2i.items()}
        gens = [
            (1, 0, 2, 3, 4), (0, 2, 1, 3, 4), (0, 1, 3, 2, 4), (0, 1, 2, 4, 3),
            (1, 2, 0, 3, 4), (0, 1, 3, 4, 2), (1, 2, 3, 0, 4), (0, 2, 3, 4, 1),
            (1, 2, 3, 4, 0), (4, 0, 1, 2, 3),
        ]
        rng.shuffle(gens)
        self.trans = torch.empty((120, 10), dtype=torch.long)
        for sid in range(120):
            sp = i2p[sid]
            for oid, gp in enumerate(gens):
                self.trans[sid, oid] = p2i[tuple(gp[sp[i]] for i in range(5))]

    def default_lengths(self):
        return 12, [12, 32, 64, 128, 256]

    def sample_batch(self, batch_size: int, seq_len: int, rng: random.Random, device: torch.device):
        init_s = torch.tensor([rng.randrange(120) for _ in range(batch_size)], dtype=torch.long)
        ops = torch.tensor([[rng.randrange(10) for _ in range(seq_len)] for _ in range(batch_size)], dtype=torch.long)
        inp = torch.cat([init_s.unsqueeze(1), ops + 120], dim=1)
        tgt = torch.full((batch_size, seq_len + 1), -100, dtype=torch.long)
        cur = init_s
        for t in range(seq_len):
            cur = self.trans[cur, ops[:, t]]
            tgt[:, t + 1] = cur
        return inp.to(device), tgt.to(device)


class MQAROverwriteTask:
    name = "mqar_overwrite"
    num_keys, num_vals = 32, 32
    VAL_BASE, NOISE_BASE, SEP = 32, 64, 80
    vocab_size = 96

    def default_lengths(self):
        return 96, [96, 256, 512, 1024]

    def sample_batch(self, batch_size: int, seq_len: int, rng: random.Random, device: torch.device):
        n_q = 8
        ctx_len = max(seq_len - 1 - 2 * n_q, 24)
        total_len = ctx_len + 1 + 2 * n_q
        inp = torch.zeros((batch_size, total_len), dtype=torch.long)
        tgt = torch.full((batch_size, total_len), -100, dtype=torch.long)
        for b in range(batch_size):
            kv = {}
            n_writes = min(16, ctx_len // 3)
            w_set = set(rng.sample(range(0, ctx_len - 1, 2), n_writes))
            used = []
            pos = 0
            while pos < ctx_len:
                if pos in w_set and pos + 1 < ctx_len:
                    k = rng.choice(used) if (used and rng.random() < 0.35) else rng.randrange(self.num_keys)
                    if k not in kv:
                        used.append(k)
                    v = rng.randrange(self.num_vals)
                    kv[k] = v
                    inp[b, pos], inp[b, pos + 1] = k, self.VAL_BASE + v
                    pos += 2
                else:
                    inp[b, pos] = self.NOISE_BASE + rng.randrange(16)
                    pos += 1
            inp[b, ctx_len] = self.SEP
            q_pos = ctx_len + 1
            for qk in rng.sample(list(kv.keys()), min(n_q, len(kv))):
                ans = self.VAL_BASE + kv[qk]
                inp[b, q_pos], inp[b, q_pos + 1] = qk, ans
                tgt[b, q_pos] = ans
                q_pos += 2
            while q_pos < total_len:
                inp[b, q_pos] = self.NOISE_BASE
                q_pos += 1
        return inp.to(device), tgt.to(device)


class DynamicNIAHTask:
    """Long-Horizon Dynamic State-Mutation Needle-in-a-Haystack (Joint Static Memory + Non-Abelian State!).

    Embeds 8 named variables (v0..v7, values in 0..15) inside noisy distractor streams up to 2048 tokens,
    applying chained SET, SWAP (non-Abelian permutation!), and ADD-MOD-16 mutations at arbitrary distances,
    then queries ALL 8 final variable states at the end.
    """
    name = "dynamic_niah"
    NUM_VARS, NUM_VALS = 8, 16
    VAR_BASE, VAL_BASE = 0, 8
    OP_SET, OP_SWAP, OP_ADD, OP_QRY, SEP = 24, 25, 26, 27, 28
    NOISE_BASE = 32
    vocab_size = 64

    def default_lengths(self):
        return 128, [128, 512, 1024, 2048]

    def sample_batch(self, batch_size: int, seq_len: int, rng: random.Random, device: torch.device):
        q_len = 1 + 3 * self.NUM_VARS
        ctx_len = max(seq_len - q_len, 48)
        total_len = ctx_len + q_len
        inp = torch.full((batch_size, total_len), self.NOISE_BASE, dtype=torch.long)
        tgt = torch.full((batch_size, total_len), -100, dtype=torch.long)

        for b in range(batch_size):
            regs = [rng.randrange(self.NUM_VALS) for _ in range(self.NUM_VARS)]
            # Schedule initial SETs for all 8 variables plus dynamic SWAP/ADD/SET mutations across ctx_len
            n_mut = max(8, min(32, (ctx_len - 24) // 8))
            total_events = self.NUM_VARS + n_mut
            slots = sorted(rng.sample(range(0, ctx_len - 3, 3), min(total_events, (ctx_len - 3) // 3)))
            # Fill distractors first
            for p in range(ctx_len):
                inp[b, p] = self.NOISE_BASE + rng.randrange(32)

            for e_idx, pos in enumerate(slots):
                if e_idx < self.NUM_VARS:
                    v = e_idx
                    inp[b, pos : pos + 3] = torch.tensor([self.OP_SET, self.VAR_BASE + v, self.VAL_BASE + regs[v]])
                else:
                    r = rng.random()
                    if r < 0.45:
                        v1, v2 = rng.sample(range(self.NUM_VARS), 2)
                        regs[v1], regs[v2] = regs[v2], regs[v1]
                        inp[b, pos : pos + 3] = torch.tensor([self.OP_SWAP, self.VAR_BASE + v1, self.VAR_BASE + v2])
                    elif r < 0.80:
                        v1, v2 = rng.sample(range(self.NUM_VARS), 2)
                        regs[v1] = (regs[v1] + regs[v2]) % self.NUM_VALS
                        inp[b, pos : pos + 3] = torch.tensor([self.OP_ADD, self.VAR_BASE + v1, self.VAR_BASE + v2])
                    else:
                        v1, val = rng.randrange(self.NUM_VARS), rng.randrange(self.NUM_VALS)
                        regs[v1] = val
                        inp[b, pos : pos + 3] = torch.tensor([self.OP_SET, self.VAR_BASE + v1, self.VAL_BASE + val])

            inp[b, ctx_len] = self.SEP
            q_pos = ctx_len + 1
            order = list(range(self.NUM_VARS))
            rng.shuffle(order)
            for v in order:
                ans = self.VAL_BASE + regs[v]
                inp[b, q_pos : q_pos + 3] = torch.tensor([self.OP_QRY, self.VAR_BASE + v, ans])
                tgt[b, q_pos + 1] = ans
                q_pos += 3
        return inp.to(device), tgt.to(device)


class VarExecBlindTask:
    """V6.1 Reviewer 8.1 Gold-Free Terminal-State Non-Commutative Variable Execution Task!

    Eliminates ALL shortcuts of `var_exec`:
      1. ZERO intermediate gold query answers in the sequence.
      2. ZERO mid-sequence SET resets (unbroken dependency chain across ALL n_ops!).
      3. Terminal queries ONLY at the end for ALL 4 registers (`[OP_QRY, REG]` -> NO gold answers leaked between queries!).
      4. Evaluates BOTH per-register accuracy AND strict all-4-registers simultaneous exact match,
         PLUS paired non-commutativity order-swap exact match (identical multiset of ops in swapped order!).
    """

    name = "var_exec_blind"
    vocab_size = 24
    VAL_BASE, REG_BASE = 0, 8
    OP_SET, OP_SWAP, OP_ROT, OP_ADD, OP_QRY, BOS = 12, 13, 14, 15, 16, 17

    def default_lengths(self):
        return 24, [24, 64, 128]

    @staticmethod
    def _apply_op(regs: list[int], op: tuple[int, int, int]) -> None:
        code, a, b = op
        if code == 13:  # SWAP
            regs[a], regs[b] = regs[b], regs[a]
        elif code == 14:  # ROT3
            c = (a + 2) % 4
            regs[a], regs[b], regs[c] = regs[b], regs[c], regs[a]
        elif code == 15:  # ADD mod 8
            regs[a] = (regs[a] + regs[b]) % 8

    def _encode_episode(self, init_vals: list[int], ops: list[tuple[int, int, int]], qry_order: list[int]):
        regs = list(init_vals)
        toks = [self.BOS]
        for r in range(4):
            toks.extend([self.OP_SET, self.REG_BASE + r, self.VAL_BASE + regs[r]])
        for op in ops:
            self._apply_op(regs, op)
            toks.extend([op[0], self.REG_BASE + op[1], self.REG_BASE + op[2]])
        tgts = [-100] * len(toks)
        for r in qry_order:
            toks.extend([self.OP_QRY, self.REG_BASE + r])
            tgts.extend([-100, self.VAL_BASE + regs[r]])
        return toks, tgts, regs

    def _sample_ops(self, n_ops: int, rng: random.Random) -> list[tuple[int, int, int]]:
        ops: list[tuple[int, int, int]] = []
        for _ in range(n_ops):
            c = rng.random()
            if c < 0.35:
                r1, r2 = rng.sample(range(4), 2)
                ops.append((self.OP_SWAP, r1, r2))
            elif c < 0.70:
                r1 = rng.randrange(4)
                ops.append((self.OP_ROT, r1, (r1 + 1) % 4))
            else:
                r1, r2 = rng.sample(range(4), 2)
                ops.append((self.OP_ADD, r1, r2))
        return ops

    def sample_batch(self, batch_size: int, n_ops: int, rng: random.Random, device: torch.device):
        seq_len = 1 + 12 + 3 * n_ops + 8  # BOS + 4*SET(3) + n_ops*(3) + 4*QRY(2)
        inp = torch.empty((batch_size, seq_len), dtype=torch.long)
        tgt = torch.empty((batch_size, seq_len), dtype=torch.long)
        for b in range(batch_size):
            init_vals = [rng.randrange(8) for _ in range(4)]
            ops = self._sample_ops(n_ops, rng)
            q_ord = list(range(4))
            rng.shuffle(q_ord)
            toks, tgts, _ = self._encode_episode(init_vals, ops, q_ord)
            inp[b] = torch.tensor(toks, dtype=torch.long)
            tgt[b] = torch.tensor(tgts, dtype=torch.long)
        return inp.to(device), tgt.to(device)

    def sample_order_swap_pairs(self, n_pairs: int, n_ops: int, rng: random.Random, device: torch.device):
        """Paired identical-multiset order-swap sequences where state_A != state_B (direct non-commutativity probe!)."""
        inps_a, tgts_a, inps_b, tgts_b = [], [], [], []
        attempts = 0
        while len(inps_a) < n_pairs and attempts < n_pairs * 20:
            attempts += 1
            init_vals = [rng.randrange(8) for _ in range(4)]
            ops_a = self._sample_ops(n_ops, rng)
            ops_b = list(ops_a)
            pos = rng.randrange(max(1, n_ops - 1))
            ops_b[pos], ops_b[pos + 1] = ops_b[pos + 1], ops_b[pos]
            q_ord = [0, 1, 2, 3]
            ta, ya, ra = self._encode_episode(init_vals, ops_a, q_ord)
            tb, yb, rb = self._encode_episode(init_vals, ops_b, q_ord)
            if ra != rb:
                inps_a.append(ta)
                tgts_a.append(ya)
                inps_b.append(tb)
                tgts_b.append(yb)
        return (
            torch.tensor(inps_a, dtype=torch.long, device=device),
            torch.tensor(tgts_a, dtype=torch.long, device=device),
            torch.tensor(inps_b, dtype=torch.long, device=device),
            torch.tensor(tgts_b, dtype=torch.long, device=device),
        )


class VarExecBlindShortTask(VarExecBlindTask):
    """V6.2 Shorter-Horizon Blind Non-Commutative Execution (train_L=8 -> eval L=8,16,24,48).

    Clears the extreme L=24 sparse-terminal credit-assignment cliff so architectures that truly
    learn non-Abelian register composition separate cleanly on All-4 EM and Order-Swap EM!
    """

    name = "var_exec_blind_short"

    def default_lengths(self):
        return 8, [8, 16, 24, 48]


TASKS = {
    "var_exec_blind_short": VarExecBlindShortTask,
    "var_exec_blind": VarExecBlindTask,
    "var_exec": VarExecTask,
    "dyck_scope": DyckScopeTask,
    "s5_lm": S5CausalLMTask,
    "mqar_overwrite": MQAROverwriteTask,
    "dynamic_niah": DynamicNIAHTask,
}


def main() -> None:
    p = argparse.ArgumentParser(description="5-Way State-Tracking & OOD Extrapolation Arena")
    p.add_argument("--task", type=str, default="all", choices=["all", *TASKS.keys()])
    p.add_argument("--archs", nargs="+", default=["holonomy_full", "holonomy_pure", "deltanet_hybrid", "mamba_hybrid", "llama_rope"])
    p.add_argument("--preset", type=str, default="small", choices=["nano", "tiny", "small", "base"])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--wilson-weight", type=float, default=0.01)
    p.add_argument("--ponder-weight", type=float, default=0.05)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="runs/arena_results.json")
    args = p.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    amp_enabled = args.bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32
    task_list = list(TASKS.keys()) if args.task == "all" else [args.task]
    summary = {"device": str(device), "preset": args.preset, "tasks": {}}

    for tname in task_list:
        task = TASKS[tname]()
        train_len, eval_lengths = task.default_lengths()
        print(f"\n{'='*80}\nARENA: {tname} | train_L={train_len} -> eval_L={eval_lengths}\n{'='*80}")
        t_res = {"train_len": train_len, "eval_lengths": eval_lengths, "archs": {}}

        for arch in args.archs:
            torch.manual_seed(args.seed)
            rng = random.Random(args.seed)
            model = build_model(arch, preset=args.preset, vocab_size=task.vocab_size).to(device)
            decay_p, no_decay_p = [], []
            for pname, pval in model.named_parameters():
                if not pval.requires_grad:
                    continue
                if (
                    pval.ndim < 2
                    or "norm" in pname
                    or "bias" in pname
                    or "log_" in pname
                    or "step_scale" in pname
                    or "step_logit" in pname
                    or "fb_weight" in pname
                    or "curv_weight" in pname
                    or "anchor_scale" in pname
                    or "s_init" in pname
                    or "mix_state" in pname
                    or "mix_in" in pname
                ):
                    no_decay_p.append(pval)
                else:
                    decay_p.append(pval)
            opt = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 0.05}, {"params": no_decay_p, "weight_decay": 0.0}],
                lr=args.lr,
                betas=(0.9, 0.95),
                fused=(device.type == "cuda"),
            )
            warmup = max(5, args.steps // 15)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lambda st: (st + 1) / warmup if st < warmup else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (st - warmup) / max(1, args.steps - warmup))),
            )
            print(f"\n>>> [{arch}] params={model.num_parameters():,}")
            t0 = time.perf_counter()
            model.train()
            for st in range(1, args.steps + 1):
                inp, tgt = task.sample_batch(args.batch_size, train_len, rng, device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    eff_wilson = args.wilson_weight if inp.shape[1] >= 24 else 0.0
                    out = model(inp, wilson_weight=eff_wilson)
                    logits = out["logits"]
                    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)
                    loss = ce
                    if model.cfg.use_wilson_curvature and eff_wilson > 0.0:
                        loss = loss + eff_wilson * out["wilson_loss"]
                    if model.eq_block is not None:
                        loss = loss + args.ponder_weight * out["ponder_loss"]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if st in (1, args.steps // 2, args.steps):
                    m = tgt != -100
                    acc = (logits.argmax(-1)[m] == tgt[m]).float().mean().item() * 100.0
                    print(f"    step {st:4d}/{args.steps} | ce={ce.item():.4f} | wilson={out['wilson_loss'].item():.4f} | acc={acc:5.1f}%")

            model.eval()
            eval_accs = {}
            exact_all4 = {}
            order_swap_em = {}
            with torch.no_grad():
                for L in eval_lengths:
                    erng = random.Random(args.seed + 10000 + L)
                    corr = tot = em_hits = em_tot = 0
                    for _ in range(args.eval_batches):
                        inp, tgt = task.sample_batch(args.batch_size, L, erng, device)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                            logits = model(inp)["logits"]
                        preds = logits.argmax(-1)
                        m = tgt != -100
                        corr += int((preds[m] == tgt[m]).sum().item())
                        tot += int(m.sum().item())
                        if tname in ("var_exec_blind", "var_exec_blind_short"):
                            for b_i in range(inp.shape[0]):
                                mb = m[b_i]
                                em_hits += int((preds[b_i][mb] == tgt[b_i][mb]).all().item())
                                em_tot += 1
                    eval_accs[L] = round(100.0 * corr / max(tot, 1), 2)
                    if tname in ("var_exec_blind", "var_exec_blind_short"):
                        exact_all4[L] = round(100.0 * em_hits / max(em_tot, 1), 2)
                        srng = random.Random(args.seed + 30000 + L)
                        ia, ya, ib, yb = task.sample_order_swap_pairs(min(128, args.batch_size * 2), L, srng, device)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                            pa = model(ia)["logits"].argmax(-1)
                            pb = model(ib)["logits"].argmax(-1)
                        ma, mb = (ya != -100), (yb != -100)
                        both_ok = 0
                        for bi in range(ia.shape[0]):
                            ok_a = bool((pa[bi][ma[bi]] == ya[bi][ma[bi]]).all().item())
                            ok_b = bool((pb[bi][mb[bi]] == yb[bi][mb[bi]]).all().item())
                            both_ok += int(ok_a and ok_b)
                        order_swap_em[L] = round(100.0 * both_ok / max(ia.shape[0], 1), 2)
            print("    [OOD EVAL] " + " | ".join(f"L={L}: {eval_accs[L]:5.1f}%" for L in eval_lengths))
            if tname in ("var_exec_blind", "var_exec_blind_short"):
                print("    [ALL-4 EM] " + " | ".join(f"L={L}: {exact_all4[L]:5.1f}%" for L in eval_lengths))
                print("    [SWAP  EM] " + " | ".join(f"L={L}: {order_swap_em[L]:5.1f}%" for L in eval_lengths))
            tt_scaling = {}
            if model.eq_block is not None:
                # Evaluate Zero-CoT Test-Time Compute Scaling K = 1, 2, 3, 4, 6, 8 at train_len & max OOD length!
                probe_lens = [train_len] if train_len == eval_lengths[-1] else [train_len, eval_lengths[-1]]
                for pL in probe_lens:
                    tt_l = {}
                    for K_test in (1, 2, 3, 4, 6, 8):
                        erng = random.Random(args.seed + 20000 + pL)
                        corr = tot = 0
                        with torch.no_grad():
                            for _ in range(args.eval_batches):
                                inp, tgt = task.sample_batch(args.batch_size, pL, erng, device)
                                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                                    logits = model(inp, think_steps_override=K_test)["logits"]
                                m = tgt != -100
                                corr += int((logits.argmax(-1)[m] == tgt[m]).sum().item())
                                tot += int(m.sum().item())
                        tt_l[str(K_test)] = round(100.0 * corr / max(tot, 1), 2)
                    tt_scaling[str(pL)] = tt_l
                    print(
                        f"    [TT-SCALE L={pL:4d}] "
                        + " | ".join(f"K={k}: {v:5.1f}%" for k, v in tt_l.items())
                    )
            t_res["archs"][arch] = {
                "params": model.num_parameters(),
                "train_time_s": round(time.perf_counter() - t0, 2),
                "eval_acc_pct": eval_accs,
                "exact_all4_pct": exact_all4,
                "order_swap_em_pct": order_swap_em,
                "tt_scaling_acc_pct": tt_scaling,
            }
        summary["tasks"][tname] = t_res

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved arena summary to {out_path.resolve()}")


if __name__ == "__main__":
    main()

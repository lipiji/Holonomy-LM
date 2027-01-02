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
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from holonomy_lm.lie_ops import pool_so4_geometry
from holonomy_lm.models import V7_ARCHS, build_model, get_preset_config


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
        if n_ops < 2 or n_pairs < 1:
            raise ValueError("Order-swap pairs require at least two operations and one pair")
        inps_a, tgts_a, inps_b, tgts_b = [], [], [], []
        attempts = 0
        while len(inps_a) < n_pairs and attempts < n_pairs * 20:
            attempts += 1
            init_vals = [rng.randrange(8) for _ in range(4)]
            ops_a = self._sample_ops(n_ops, rng)
            ops_b = list(ops_a)
            pos = rng.randrange(n_ops - 1)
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


class CondA5Task:
    """V7-Continuous Flagship Mechanism Task: Bluebird 5-Position Conditional A_5 World!

    5 objects (0..4) occupy 5 positions (0..4) as an S_5 permutation.
    Unconditional S_5 actions (SWAP, 3-cycle ROT3) interleave with balanced 50/50 state-conditioned
    A_5 3-cycles that preserve the checked position (exact A^T u_check == 0 solution exists in 4D simplex!):
      - OP_COND_ROT3   (mode=0): if obj == state[check_pos], 3-cycle first 3 other positions; else no-op
      - OP_COND_IFELSE (mode=1): if obj == state[check_pos], 3-cycle clockwise; else 3-cycle counter-clockwise
    Gold-free terminal queries for ALL 5 positions + built-in 4-way SO(4) counterfactual swap benchmark!
    """

    name = "cond_a5"
    vocab_size = 24
    OBJ_BASE = 0       # 0..4
    POS_BASE = 5       # 5..9
    OP_SWAP = 10
    OP_ROT3 = 11
    OP_COND_ROT3 = 12
    OP_COND_IFELSE = 13
    OP_QRY = 14
    BOS = 15
    PAD_ARG = 16

    def default_lengths(self):
        return 8, [8, 16, 32, 64]

    @staticmethod
    def _other_three(check_pos: int) -> tuple[int, int, int]:
        others = [p for p in range(5) if p != check_pos]
        return others[0], others[1], others[2]

    @classmethod
    def _apply_op(cls, state: list[int], op: tuple[int, int, int, int]) -> bool | None:
        code, a, b, c = op
        if code == cls.OP_SWAP:
            state[a], state[b] = state[b], state[a]
            return None
        if code == cls.OP_ROT3:
            state[a], state[b], state[c] = state[b], state[c], state[a]
            return None
        if code == cls.OP_COND_ROT3:
            # a = target_obj, b = check_pos
            cond = (state[b] == a)
            if cond:
                p1, p2, p3 = cls._other_three(b)
                state[p1], state[p2], state[p3] = state[p2], state[p3], state[p1]
            return cond
        if code == cls.OP_COND_IFELSE:
            cond = (state[b] == a)
            p1, p2, p3 = cls._other_three(b)
            if cond:
                state[p1], state[p2], state[p3] = state[p2], state[p3], state[p1]
            else:
                state[p1], state[p2], state[p3] = state[p3], state[p1], state[p2]
            return cond
        return None

    @classmethod
    def _op_to_tokens(cls, op: tuple[int, int, int, int]) -> list[int]:
        code, a, b, c = op
        if code == cls.OP_SWAP:
            return [code, cls.POS_BASE + a, cls.POS_BASE + b, cls.PAD_ARG]
        if code == cls.OP_ROT3:
            return [code, cls.POS_BASE + a, cls.POS_BASE + b, cls.POS_BASE + c]
        return [code, cls.OBJ_BASE + a, cls.POS_BASE + b, cls.PAD_ARG]

    def _encode_episode(
        self,
        init_state: list[int],
        ops: list[tuple[int, int, int, int]],
        qry_order: list[int],
        override_final_branch: bool | None = None,
    ):
        state = list(init_state)
        toks = [self.BOS] + [self.OBJ_BASE + o for o in state]
        for idx, op in enumerate(ops):
            if override_final_branch is not None and idx == len(ops) - 1 and op[0] in (self.OP_COND_ROT3, self.OP_COND_IFELSE):
                code, _, check_pos, _ = op
                p1, p2, p3 = self._other_three(check_pos)
                if override_final_branch:
                    state[p1], state[p2], state[p3] = state[p2], state[p3], state[p1]
                elif code == self.OP_COND_IFELSE:
                    state[p1], state[p2], state[p3] = state[p3], state[p1], state[p2]
            else:
                self._apply_op(state, op)
            toks.extend(self._op_to_tokens(op))
        tgts = [-100] * len(toks)
        for p in qry_order:
            toks.extend([self.OP_QRY, self.POS_BASE + p])
            tgts.extend([-100, self.OBJ_BASE + state[p]])
        return toks, tgts, state

    def _sample_episode_spec(self, n_ops: int, rng: random.Random, force_final_cond: bool | None = None):
        init_state = list(range(5))
        rng.shuffle(init_state)
        state = list(init_state)
        ops: list[tuple[int, int, int, int]] = []
        for step in range(n_ops):
            is_last = (step == n_ops - 1)
            r = rng.random()
            if is_last or r < 0.45:
                check_pos = rng.randrange(5)
                want_true = (rng.random() < 0.5) if (not is_last or force_final_cond is None) else bool(force_final_cond)
                if want_true:
                    target_obj = state[check_pos]
                else:
                    others = [o for o in range(5) if o != state[check_pos]]
                    target_obj = rng.choice(others)
                code = self.OP_COND_IFELSE if rng.random() < 0.5 else self.OP_COND_ROT3
                op = (code, target_obj, check_pos, 0)
            elif r < 0.72:
                p1, p2 = rng.sample(range(5), 2)
                op = (self.OP_SWAP, p1, p2, 0)
            else:
                p1, p2, p3 = rng.sample(range(5), 3)
                op = (self.OP_ROT3, p1, p2, p3)
            self._apply_op(state, op)
            ops.append(op)
        return init_state, ops

    def sample_batch(self, batch_size: int, n_ops: int, rng: random.Random, device: torch.device):
        seq_len = 6 + 4 * n_ops + 10  # BOS+5 + n_ops*4 + 5*QRY(2)
        inp = torch.empty((batch_size, seq_len), dtype=torch.long)
        tgt = torch.empty((batch_size, seq_len), dtype=torch.long)
        for b in range(batch_size):
            init_state, ops = self._sample_episode_spec(n_ops, rng)
            q_ord = list(range(5))
            rng.shuffle(q_ord)
            toks, tgts, _ = self._encode_episode(init_state, ops, q_ord)
            inp[b] = torch.tensor(toks, dtype=torch.long)
            tgt[b] = torch.tensor(tgts, dtype=torch.long)
        return inp.to(device), tgt.to(device)

    def sample_causal_swap_benchmark(self, n_samples: int, n_ops: int, rng: random.Random, device: torch.device):
        """Construct aligned (A, A_same, B_opp) triplets sharing the EXACT final conditional instruction!

        At the 4 token positions of the final conditional op (`cond_mask`), swapping ONLY the feedback
        read-port frame C_{t-1}^{read} from B_opp into A tests whether A executes B_opp's opposite branch
        on A's OWN pre-branch state (`tgt_counterfactual`)!
        """
        if n_ops < 1 or n_samples < 1:
            raise ValueError("Causal swaps require at least one operation and one sample")
        inps_a, tgts_a, tgts_cf = [], [], []
        inps_same, inps_opp = [], []
        q_ord = [0, 1, 2, 3, 4]
        for i in range(n_samples):
            cond_a = (i % 2 == 0)
            check_pos = rng.randrange(5)
            target_obj = rng.randrange(5)
            code = self.OP_COND_IFELSE if (i % 4 < 2) else self.OP_COND_ROT3
            final_op = (code, target_obj, check_pos, 0)

            def _make_prefix_for(want_match: bool):
                while True:
                    init_s = list(range(5))
                    rng.shuffle(init_s)
                    st = list(init_s)
                    prefix_ops = []
                    for _ in range(n_ops - 1):
                        rr = rng.random()
                        if rr < 0.45:
                            p1, p2 = rng.sample(range(5), 2)
                            op = (self.OP_SWAP, p1, p2, 0)
                        elif rr < 0.80:
                            p1, p2, p3 = rng.sample(range(5), 3)
                            op = (self.OP_ROT3, p1, p2, p3)
                        else:
                            cp = rng.randrange(5)
                            to = st[cp] if rng.random() < 0.5 else rng.choice([o for o in range(5) if o != st[cp]])
                            op = (self.OP_COND_ROT3, to, cp, 0)
                        self._apply_op(st, op)
                        prefix_ops.append(op)
                    # Adjust init permutation if needed so exact final condition holds without bias!
                    if (st[check_pos] == target_obj) == want_match:
                        return init_s, prefix_ops + [final_op]

            init_a, ops_a = _make_prefix_for(cond_a)
            init_s, ops_s = _make_prefix_for(cond_a)
            init_b, ops_b = _make_prefix_for(not cond_a)

            ta, ya, _ = self._encode_episode(init_a, ops_a, q_ord)
            _, ycf, _ = self._encode_episode(init_a, ops_a, q_ord, override_final_branch=(not cond_a))
            ts, _, _ = self._encode_episode(init_s, ops_s, q_ord)
            tb, _, _ = self._encode_episode(init_b, ops_b, q_ord)

            inps_a.append(ta)
            tgts_a.append(ya)
            tgts_cf.append(ycf)
            inps_same.append(ts)
            inps_opp.append(tb)

        seq_len = len(inps_a[0])
        cond_start = 6 + 4 * (n_ops - 1)
        cond_mask = torch.zeros((n_samples, seq_len), dtype=torch.bool, device=device)
        cond_mask[:, cond_start : cond_start + 4] = True
        return (
            torch.tensor(inps_a, dtype=torch.long, device=device),
            torch.tensor(tgts_a, dtype=torch.long, device=device),
            torch.tensor(tgts_cf, dtype=torch.long, device=device),
            torch.tensor(inps_same, dtype=torch.long, device=device),
            torch.tensor(inps_opp, dtype=torch.long, device=device),
            cond_mask,
        )


class DynAliasQuadTask:
    """V7-Continuous Mechanism Task #2: Dynamic Alias Binding + 4-Way Counterfactual Quadruplet Probe!

    4 aliases (A0..A3) dynamically bind to 4 underlying registers (R0..R3) holding values in 0..7.
    Operations mix alias rebinding (BIND_SWAP), physical register swap (REG_SWAP), indirect addition
    (ALIAS_ADD), and state-threshold conditional step (COND_STEP: val[bind[flag]] >= 4 ? +1 : -1 mod 8).
    Evaluates strict All-4 EM AND 4-Way Counterfactual Quadruplet EM (all 4 perturbations exact!).
    """

    name = "dyn_alias_quad"
    vocab_size = 24
    VAL_BASE = 0     # 0..7
    ALIAS_BASE = 8   # 8..11
    REG_BASE = 12    # 12..15
    OP_BIND_SWAP = 16
    OP_REG_SWAP = 17
    OP_ALIAS_ADD = 18
    OP_COND_STEP = 19
    OP_QRY = 20
    BOS = 21

    def default_lengths(self):
        return 8, [8, 16, 24, 48]

    @classmethod
    def _apply_op(cls, bind: list[int], regs: list[int], op: tuple[int, int, int]) -> None:
        code, a, b = op
        if code == cls.OP_BIND_SWAP:
            bind[a], bind[b] = bind[b], bind[a]
        elif code == cls.OP_REG_SWAP:
            regs[a], regs[b] = regs[b], regs[a]
        elif code == cls.OP_ALIAS_ADD:
            regs[bind[a]] = (regs[bind[a]] + regs[bind[b]]) % 8
        elif code == cls.OP_COND_STEP:
            delta = 1 if regs[bind[a]] >= 4 else -1
            regs[bind[b]] = (regs[bind[b]] + delta) % 8

    @classmethod
    def _op_to_tokens(cls, op: tuple[int, int, int]) -> list[int]:
        code, a, b = op
        if code == cls.OP_REG_SWAP:
            return [code, cls.REG_BASE + a, cls.REG_BASE + b]
        return [code, cls.ALIAS_BASE + a, cls.ALIAS_BASE + b]

    def _encode_episode(
        self,
        init_regs: list[int],
        ops: list[tuple[int, int, int]],
        qry_order: list[int],
        init_bind: list[int] | None = None,
    ):
        bind = [0, 1, 2, 3] if init_bind is None else list(init_bind)
        regs = list(init_regs)
        toks = [self.BOS] + [self.VAL_BASE + v for v in regs]
        for op in ops:
            self._apply_op(bind, regs, op)
            toks.extend(self._op_to_tokens(op))
        tgts = [-100] * len(toks)
        for a in qry_order:
            toks.extend([self.OP_QRY, self.ALIAS_BASE + a])
            tgts.extend([-100, self.VAL_BASE + regs[bind[a]]])
        return toks, tgts, [regs[bind[a]] for a in range(4)]

    def _sample_ops(self, n_ops: int, rng: random.Random) -> list[tuple[int, int, int]]:
        ops: list[tuple[int, int, int]] = []
        for step in range(n_ops):
            is_last = (step == n_ops - 1)
            r = rng.random()
            a, b = rng.sample(range(4), 2)
            if is_last or r < 0.30:
                ops.append((self.OP_COND_STEP, a, b))
            elif r < 0.55:
                ops.append((self.OP_BIND_SWAP, a, b))
            elif r < 0.78:
                ops.append((self.OP_REG_SWAP, a, b))
            else:
                ops.append((self.OP_ALIAS_ADD, a, b))
        return ops

    def sample_batch(self, batch_size: int, n_ops: int, rng: random.Random, device: torch.device):
        seq_len = 5 + 3 * n_ops + 8  # BOS+4 + n_ops*3 + 4*QRY(2)
        inp = torch.empty((batch_size, seq_len), dtype=torch.long)
        tgt = torch.empty((batch_size, seq_len), dtype=torch.long)
        for b in range(batch_size):
            init_regs = [rng.randrange(8) for _ in range(4)]
            ops = self._sample_ops(n_ops, rng)
            q_ord = list(range(4))
            rng.shuffle(q_ord)
            toks, tgts, _ = self._encode_episode(init_regs, ops, q_ord)
            inp[b] = torch.tensor(toks, dtype=torch.long)
            tgt[b] = torch.tensor(tgts, dtype=torch.long)
        return inp.to(device), tgt.to(device)

    def sample_quadruplet_batches(self, n_quads: int, n_ops: int, rng: random.Random, device: torch.device):
        """Select XOR quadruplets where each factor flips the actual final branch."""
        if n_ops < 2 or n_quads < 1:
            raise ValueError("Quadruplets require a binding op, a final condition and at least one group")
        qs_inp: list[list[list[int]]] = [[], [], [], []]
        qs_tgt: list[list[list[int]]] = [[], [], [], []]
        q_ord = [0, 1, 2, 3]
        for _ in range(n_quads * 256):
            init_regs = [rng.randrange(8) for _ in range(4)]
            ops = self._sample_ops(n_ops, rng)
            a_f, a_t = ops[-1][1], ops[-1][2]
            other_a = rng.choice([x for x in range(4) if x not in (a_f, a_t)])
            ops_base = [(self.OP_BIND_SWAP, a_f, other_a)] + ops[1:]
            ops_alt = [(self.OP_BIND_SWAP, a_t, other_a)] + ops[1:]
            regs_flip = list(init_regs)
            for reg in rng.sample(range(4), 2):
                regs_flip[reg] = (regs_flip[reg] + 4) % 8
            variants = [
                (init_regs, ops_base),
                (init_regs, ops_alt),
                (regs_flip, ops_base),
                (regs_flip, ops_alt),
            ]
            # Rebinding, physical swaps and arithmetic can all erase a proposed
            # threshold flip. Replay each prefix and test the actual flag.
            branches = []
            for ir, op_seq in variants:
                bind, regs = list(range(4)), list(ir)
                for op in op_seq[:-1]:
                    self._apply_op(bind, regs, op)
                branches.append(regs[bind[a_f]] >= 4)
            if not (branches[0] == branches[3] != branches[1] == branches[2]):
                continue
            episodes = [self._encode_episode(ir, op_seq, q_ord) for ir, op_seq in variants]
            if len({tuple(state) for _, _, state in episodes}) != 4:
                continue
            for vi, (tk, tg, _) in enumerate(episodes):
                qs_inp[vi].append(tk)
                qs_tgt[vi].append(tg)
            if len(qs_inp[0]) == n_quads:
                break
        else:
            raise RuntimeError("Could not sample enough distinct XOR quadruplets")
        return [
            (
                torch.tensor(qs_inp[vi], dtype=torch.long, device=device),
                torch.tensor(qs_tgt[vi], dtype=torch.long, device=device),
            )
            for vi in range(4)
        ]


TASKS = {
    "cond_a5": CondA5Task,
    "dyn_alias_quad": DynAliasQuadTask,
    "var_exec_blind_short": VarExecBlindShortTask,
    "var_exec_blind": VarExecBlindTask,
    "var_exec": VarExecTask,
    "dyck_scope": DyckScopeTask,
    "s5_lm": S5CausalLMTask,
    "mqar_overwrite": MQAROverwriteTask,
    "dynamic_niah": DynamicNIAHTask,
}


TERMINAL_QUERY_TASKS = {
    "var_exec_blind", "var_exec_blind_short", "cond_a5", "dyn_alias_quad",
    "mqar_overwrite", "dynamic_niah",
}


def _exact_hits(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    valid = targets != -100
    return valid.any(dim=1) & ((preds == targets) | ~valid).all(dim=1)


def _batch_counts(preds: torch.Tensor, targets: torch.Tensor, terminal_only: bool) -> torch.Tensor:
    """Return correct and total counts for all labels, end, and temporal last quarter."""
    valid = targets != -100
    hits = valid & (preds == targets)
    if terminal_only:
        # Query order at the end is arbitrary. Score the whole queried state.
        end_hits = _exact_hits(preds, targets).sum()
        end_total = valid.any(dim=1).sum()
        tail_hits = tail_total = end_total.new_zeros(())
    else:
        remaining = valid.flip(1).cumsum(1).flip(1)
        end = valid & (remaining == 1)
        tail = valid & (remaining <= (remaining[:, :1] + 3) // 4)
        end_hits, end_total = (hits & end).sum(), end.sum()
        tail_hits, tail_total = (hits & tail).sum(), tail.sum()
    return torch.stack([hits.sum(), valid.sum(), end_hits, end_total, tail_hits, tail_total])


def _causal_metrics(model, batch) -> dict[str, float | int | None]:
    """Compare both swaps on the same population of clean, fully correct episodes."""
    ia, ya, ycf, isame, iopp, cmask = batch
    if not torch.equal(ya == -100, ycf == -100) or (ya == ycf).all(dim=1).any():
        raise ValueError("Each causal episode requires aligned, distinct branch targets")
    mode = getattr(model.cfg, "closed_loop_mode", "none")
    # Use the intervention code path for clean and donor frames too. This keeps
    # a difference between the fused and reference scans out of the contrast.
    noop = {"mode": "none"} if mode == "closed_loop_c" else None
    clean = model(ia, cl_intervention=noop)["logits"].argmax(-1)
    correct = _exact_hits(clean, ya)
    n = ya.shape[0]
    eligible = int(correct.sum().item())

    def em(preds, targets):
        return round(100.0 * _exact_hits(preds, targets).sum().item() / n, 2)

    def intervene(kind, donor=None):
        intervention = {"mode": kind, "token_mask": cmask}
        if donor is not None:
            intervention["donor_frames"] = model(donor, cl_intervention=noop, return_aux=True)["cl_prev_frames"]
        return model(ia, cl_intervention=intervention)["logits"].argmax(-1)

    stats = {
        "n_samples": n,
        "clean_correct_count": eligible,
        "clean_em_pct": round(100.0 * eligible / n, 2),
    }
    if mode in ("frame_free_b", "closed_loop_c"):
        stats["zero_gamma_em_pct"] = em(intervene("zero_gamma"), ya)
    if mode == "closed_loop_c":
        stats["identity_frame_em_pct"] = em(intervene("identity_frame"), ya)
        same = intervene("swap_frame", isame)
        opposite = intervene("swap_frame", iopp)
        stats["same_cond_swap_em_pct"] = em(same, ya)
        stats["counter_cond_orig_em_pct"] = em(opposite, ya)
        stats["counter_cond_target_em_pct"] = em(opposite, ycf)
        same_flips = int((correct & _exact_hits(same, ycf)).sum().item())
        opp_flips = int((correct & _exact_hits(opposite, ycf)).sum().item())
        stats["same_cond_flip_count"] = same_flips
        stats["counter_cond_flip_count"] = opp_flips
        stats["same_cond_flip_em_pct"] = round(100.0 * same_flips / eligible, 2) if eligible else None
        stats["counter_cond_flip_em_pct"] = round(100.0 * opp_flips / eligible, 2) if eligible else None
        stats["flip_gap_pp"] = round(100.0 * (opp_flips - same_flips) / eligible, 2) if eligible else None
    return stats


def _sync_time(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _save_summary(out_path: Path, summary: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode="w", dir=out_path.parent, encoding="utf-8", delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            json.dump(summary, tmp, indent=2, allow_nan=False)
        tmp_path.replace(out_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _feedback_seed(seed):
    # Change the low 32 bits used by the CPU generator even for a 64-bit seed.
    return (seed ^ 0x9E3779B9) & 0xFFFFFFFF


def _arena_model(arch, preset, vocab_size, seed, align_v7_init):
    """Use the seeded A baseline for shared parameters, even in a C-only run."""
    if not align_v7_init:
        return build_model(arch, preset=preset, vocab_size=vocab_size)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        reference = build_model("v7_open_a", preset=preset, vocab_size=vocab_size)
        if arch == "v7_open_a":
            return reference
        # An independent stream prevents the extra B/C/C0 projections from
        # reusing A's subsequent FFN draws. Preserve the intentional C0 bias.
        torch.random.default_generator.manual_seed(_feedback_seed(seed))
        model = build_model(arch, preset=preset, vocab_size=vocab_size)
    missing, unexpected = model.load_state_dict(reference.state_dict(), strict=False)
    if unexpected or not missing or any(".mixer.cl_" not in k for k in missing):
        raise ValueError(f"Unexpected V7 parameter mismatch: {missing=}, {unexpected=}")
    return model


def _train_schedule(train_lengths, steps, seed):
    """One length per batch, balanced across shuffled blocks without padding."""
    rng = random.Random(seed + 60000)
    block = list(train_lengths)
    schedule = []
    while len(schedule) < steps:
        rng.shuffle(block)
        schedule.extend(block)
    return schedule[:steps]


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
    p.add_argument("--course", choices=["1", "2", "4", "mix"],
                   help="Independent short training run on cond_a5 or dyn_alias_quad (mix = 1..4)")
    p.add_argument("--align-v7-init", action="store_true",
                   help="Match all shared V7 tensors to the same-seed A initialization")
    p.add_argument("--out", type=str, default="runs/arena_results.json")
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.eval_batches) < 1:
        p.error("steps, batch-size and eval-batches must be positive")
    if args.course and args.task not in ("cond_a5", "dyn_alias_quad"):
        p.error("--course requires --task cond_a5 or --task dyn_alias_quad")
    if args.align_v7_init and not set(args.archs).issubset(V7_ARCHS):
        p.error("--align-v7-init requires V7 architectures")

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    amp_enabled = args.bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32
    task_list = list(TASKS.keys()) if args.task == "all" else [args.task]
    summary = {k: v for k, v in vars(args).items() if k != "out"}
    summary.update(device=str(device), tasks={})
    if args.align_v7_init:
        summary["feedback_seed"] = _feedback_seed(args.seed)

    for tname in task_list:
        task = TASKS[tname]()
        train_len, eval_lengths = task.default_lengths()
        if args.course:
            train_len = "mix" if args.course == "mix" else int(args.course)
            eval_lengths = [1, 2, 4, 8, 16]
        train_lengths = [1, 2, 3, 4] if train_len == "mix" else [train_len]
        schedule = _train_schedule(train_lengths, args.steps, args.seed)
        # Probe every in-distribution evaluation length plus shared L=4/8 anchors.
        causal_lengths = {*train_lengths, 4, 8} if args.course else {train_len, eval_lengths[min(1, len(eval_lengths) - 1)]}
        terminal_only = tname in TERMINAL_QUERY_TASKS
        v62_d_ff = get_preset_config("holonomy_v62", args.preset, vocab_size=task.vocab_size).d_ff
        print(f"\n{'='*80}\nARENA: {tname} | train_L={train_len} -> eval_L={eval_lengths}\n{'='*80}")
        t_res = {"train_len": train_len, "eval_lengths": eval_lengths, "archs": {}}
        t_res["train_steps_by_length"] = {L: schedule.count(L) for L in train_lengths}
        t_res["end_metric"] = "terminal_queries_em" if terminal_only else "last_label_accuracy"
        if tname == "dyn_alias_quad":
            t_res["quadruplet_filter"] = "final_branch_xor_distinct_states"

        for arch in args.archs:
            torch.manual_seed(args.seed)
            rng = random.Random(args.seed)
            model = _arena_model(arch, args.preset, task.vocab_size, args.seed, args.align_v7_init).to(device)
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
            t0 = _sync_time(device)
            model.train()
            for st, batch_len in enumerate(schedule, start=1):
                inp, tgt = task.sample_batch(args.batch_size, batch_len, rng, device)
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=bool(args.course))
                opt.step()
                sched.step()
                if st in (1, args.steps // 2, args.steps):
                    m = tgt != -100
                    acc = (logits.argmax(-1)[m] == tgt[m]).float().mean().item() * 100.0
                    print(f"    step {st:4d}/{args.steps} | ce={ce.item():.4f} | wilson={out['wilson_loss'].item():.4f} | acc={acc:5.1f}%")

            train_end = _sync_time(device)
            model.eval()
            eval_accs = {}
            tail_q4_accs = {}
            end_accs = {}
            exact_all = {}
            order_swap_em = {}
            quadruplet_em = {}
            causal_interventions = {}
            geom_by_length = {}
            need_v7_aux = getattr(model.cfg, "closed_loop_mode", "none") == "closed_loop_c"

            with torch.no_grad():
                for L in eval_lengths:
                    erng = random.Random(args.seed + 10000 + L)
                    counts = torch.zeros(6, device=device, dtype=torch.long)
                    batch_geometry = []
                    for _ in range(args.eval_batches):
                        inp, tgt = task.sample_batch(args.batch_size, L, erng, device)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                            out_e = model(inp, return_aux=need_v7_aux)
                            logits = out_e["logits"]
                        if need_v7_aux:
                            batch_geometry.append(out_e["v7_geom_stats"])
                        counts += _batch_counts(logits.argmax(-1), tgt, terminal_only)
                        del out_e
                    if batch_geometry:
                        geom_by_length[L] = pool_so4_geometry(batch_geometry)

                    corr, tot, end_corr, end_tot, tail_corr, tail_tot = counts.tolist()
                    eval_accs[L] = round(100.0 * corr / max(tot, 1), 2)
                    if tail_tot:
                        tail_q4_accs[L] = round(100.0 * tail_corr / tail_tot, 2)
                    end_accs[L] = round(100.0 * end_corr / max(end_tot, 1), 2)
                    if tname in ("var_exec_blind", "var_exec_blind_short", "cond_a5", "dyn_alias_quad"):
                        # Keep the original JSON field for older Arena consumers.
                        exact_all[L] = end_accs[L]

                    if tname in ("var_exec_blind", "var_exec_blind_short"):
                        srng = random.Random(args.seed + 30000 + L)
                        ia, ya, ib, yb = task.sample_order_swap_pairs(min(128, args.batch_size * 2), L, srng, device)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                            pa = model(ia)["logits"].argmax(-1)
                            pb = model(ib)["logits"].argmax(-1)
                        both_ok = _exact_hits(pa, ya) & _exact_hits(pb, yb)
                        order_swap_em[L] = round(100.0 * both_ok.sum().item() / len(both_ok), 2)

                    if tname == "dyn_alias_quad" and L < 2:
                        # A final conditional alone has no preceding alias binding.
                        quadruplet_em[L] = None
                    elif tname == "dyn_alias_quad":
                        qrng = random.Random(args.seed + 40000 + L)
                        q_batches = task.sample_quadruplet_batches(min(64, args.batch_size), L, qrng, device)
                        all_ok = torch.ones(q_batches[0][0].shape[0], dtype=torch.bool, device=device)
                        for qi, qt in q_batches:
                            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                                qp = model(qi)["logits"].argmax(-1)
                            all_ok &= _exact_hits(qp, qt)
                        quadruplet_em[L] = round(100.0 * all_ok.sum().item() / len(all_ok), 2)

                    if tname == "cond_a5" and L in causal_lengths:
                        crng = random.Random(args.seed + 50000 + L)
                        batch = task.sample_causal_swap_benchmark(min(128, args.batch_size * 2), L, crng, device)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                            causal_interventions[str(L)] = _causal_metrics(model, batch)

            v7_geom_report = pool_so4_geometry(list(geom_by_length.values()))
            print("    [OOD EVAL] " + " | ".join(f"L={L}: {eval_accs[L]:5.1f}%" for L in eval_lengths))
            if tail_q4_accs:
                print("    [TAIL  Q4] " + " | ".join(f"L={L}: {pct:5.1f}%" for L, pct in tail_q4_accs.items()))
            end_label = "END   EM" if terminal_only else "END  ACC"
            print(f"    [{end_label}] " + " | ".join(f"L={L}: {end_accs[L]:5.1f}%" for L in eval_lengths))
            if order_swap_em:
                print("    [SWAP  EM] " + " | ".join(f"L={L}: {order_swap_em[L]:5.1f}%" for L in eval_lengths))
            if quadruplet_em:
                print("    [QUAD  EM] " + " | ".join(
                    f"L={L}: {pct:5.1f}%" if pct is not None else f"L={L}: N/A"
                    for L, pct in quadruplet_em.items()
                ))
            if causal_interventions:
                for lk, cv in causal_interventions.items():
                    print(f"    [CAUSAL SO(4) L={lk}] " + " | ".join(
                        f"{k}={v if v is not None else 'N/A'}" for k, v in cv.items()
                    ))
            if v7_geom_report:
                print(
                    f"    [V7 GEOM ] compat={v7_geom_report.get('compat_ratio', 0):.4f} "
                    f"(rand={v7_geom_report.get('compat_ratio_rand', 0):.4f}, align={v7_geom_report.get('compat_alignment', 0):+.4f}) | "
                    f"diffeo={100*v7_geom_report.get('diffeo_exact_frac', 0):.1f}% "
                    f"(goldilocks={100*v7_geom_report.get('goldilocks_frac', 0):.1f}%) | "
                    f"J={v7_geom_report.get('jacobian_mean', 1):.4f}+/-{v7_geom_report.get('jacobian_std', 0):.4f} | "
                    f"|gamma|={v7_geom_report.get('gamma_abs_mean', 0):.4f}"
                )
            tt_scaling = {}
            if model.eq_block is not None:
                # Evaluate Zero-CoT Test-Time Compute Scaling K = 1, 2, 3, 4, 6, 8 at train_len & max OOD length!
                probe_lens = list(dict.fromkeys([max(train_lengths), eval_lengths[-1]]))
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
            eval_end = _sync_time(device)
            t_res["archs"][arch] = {
                "params": model.num_parameters(),
                "d_ff": model.cfg.d_ff,
                "v62_d_ff": v62_d_ff,
                "train_time_s": round(train_end - t0, 2),
                "eval_time_s": round(eval_end - train_end, 2),
                "eval_acc_pct": eval_accs,
                "tail_q4_acc_pct": tail_q4_accs,
                "end_acc_pct": end_accs,
                "exact_all4_pct": exact_all,
                "order_swap_em_pct": order_swap_em,
                "quadruplet_em_pct": quadruplet_em,
                "causal_interventions": causal_interventions,
                "v7_geom_by_length": geom_by_length,
                "v7_geom_stats": v7_geom_report,
                "tt_scaling_acc_pct": tt_scaling,
            }
        summary["tasks"][tname] = t_res

    out_path = Path(args.out)
    _save_summary(out_path, summary)
    print(f"\nSaved arena summary to {out_path.resolve()}")


if __name__ == "__main__":
    main()

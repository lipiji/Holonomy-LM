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


TASKS = {"var_exec": VarExecTask, "dyck_scope": DyckScopeTask, "s5_lm": S5CausalLMTask, "mqar_overwrite": MQAROverwriteTask}


def main() -> None:
    p = argparse.ArgumentParser(description="5-Way State-Tracking & OOD Extrapolation Arena")
    p.add_argument("--task", type=str, default="all", choices=["all", *TASKS.keys()])
    p.add_argument("--archs", nargs="+", default=["holonomy_full", "holonomy_pure", "deltanet_hybrid", "mamba_hybrid", "llama_rope"])
    p.add_argument("--preset", type=str, default="small", choices=["nano", "tiny", "small", "base"])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wilson-weight", type=float, default=0.02)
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
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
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
                    out = model(inp, wilson_weight=args.wilson_weight)
                    logits = out["logits"]
                    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)
                    loss = ce
                    if model.cfg.use_wilson_curvature:
                        loss = loss + args.wilson_weight * out["wilson_loss"]
                    if model.eq_block is not None:
                        loss = loss + 0.005 * out["ponder_loss"]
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
            with torch.no_grad():
                for L in eval_lengths:
                    erng = random.Random(args.seed + 10000 + L)
                    corr = tot = 0
                    for _ in range(args.eval_batches):
                        inp, tgt = task.sample_batch(args.batch_size, L, erng, device)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                            logits = model(inp)["logits"]
                        m = tgt != -100
                        corr += int((logits.argmax(-1)[m] == tgt[m]).sum().item())
                        tot += int(m.sum().item())
                    eval_accs[L] = round(100.0 * corr / max(tot, 1), 2)
            print("    [OOD EVAL] " + " | ".join(f"L={L}: {eval_accs[L]:5.1f}%" for L in eval_lengths))
            t_res["archs"][arch] = {
                "params": model.num_parameters(),
                "train_time_s": round(time.perf_counter() - t0, 2),
                "eval_acc_pct": eval_accs,
            }
        summary["tasks"][tname] = t_res

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved arena summary to {out_path.resolve()}")


if __name__ == "__main__":
    main()

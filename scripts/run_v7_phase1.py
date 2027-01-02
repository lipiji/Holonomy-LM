"""Isolated reproduction of the archived 57M V7-C run, with finite-step diagnostics."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

if __package__:
    from . import v7_suite
else:
    import v7_suite

ROOT = Path(__file__).resolve().parents[1]
# results/exp_v7_abc_part1/log_v7_abc.txt, Stage 2
DIGESTS = {
    "train": "e65906d2d6ca0bfd5c1dcd60b8b79e48e68b526667505e3b445b97b544b2a714",
    "val": "864bfd8028cd3979c38415d89f4e54056b01fffd92c24f36cd0b6322470de01c",
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data_cache/general_code_mix_disjoint_150m_bpe")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--stop-at-step", type=int, default=400)
    p.add_argument("--diag-v7-every", type=int, default=20)
    p.add_argument("--replay", type=Path, help="Path to the failure/ directory from this launcher")
    p.add_argument("--master-port", type=int, default=29544)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if not 1 <= args.stop_at_step <= 2200 or args.diag_v7_every < 1:
        p.error("Expected cutoff in 1..2200 and a positive reporting interval")
    out = args.out_dir or ROOT / "runs/v7_phase1" / ("replay" if args.replay else "closed_c")
    data = args.data_dir.resolve()
    # Run this in a separate process. A skipped test must not count as a CUDA pass.
    check = [sys.executable, "-B", "tests/test_triton_kernel.py", "--v7-long-only"]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=4",
           f"--master_port={args.master_port}", "scripts/train_base.py", "--arch", "v7_closed_c",
           "--preset", "small", "--data-dir", str(data), "--seq-len", "1024",
           "--eval-lengths", "512", "1024", "2048", "4096", "--batch-size", "8",
           "--grad-accum", "2", "--seed", "42", "--steps", "2200", "--eval-every", "1100",
           "--lr", "6e-4", "--wilson-weight", "0.0", "--ponder-weight", "0.0", "--bf16",
           "--out-dir", str(out.resolve()), "--diag-v7-every", str(args.diag_v7_every)]
    if args.replay:
        cmd.extend(["--diag-replay", str(args.replay.resolve())])
    else:
        cmd.extend(["--stop-at-step", str(args.stop_at_step)])
    for command in (check, cmd):
        print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    if out.exists() and any(out.iterdir()):
        p.error(f"Refusing to mix with prior evidence in {out}. Use a new --out-dir.")
    if args.replay:
        for name in ["pre_step.pt", *(f"rank_{r:03d}.pt" for r in range(4))]:
            if not (args.replay / name).is_file():
                p.error(f"Missing {args.replay / name}")
    v7_suite.validate_shards(data, "general_code_mix")
    meta = v7_suite.read_result(data / "meta.json")
    if meta["tokenizer"] != "tiktoken-gpt2" or meta["vocab_size"] != 50304:
        p.error("Expected the original tiktoken-gpt2 vocabulary padded to 50304")
    for split, expected in DIGESTS.items():
        if v7_suite.file_digest(data / f"{split}.bin") != expected:
            p.error(f"{split}.bin differs from the archived V7-C experiment")
    import torch
    if torch.cuda.device_count() < 4:
        p.error("Expected four visible GPUs for the archived V7-C experiment")
    env = dict(os.environ, OMP_NUM_THREADS="4", NCCL_DEBUG="WARN", PYTHONUNBUFFERED="1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run(check, cwd=ROOT, env=env, check=True)
    print("[Phase 1] CUDA/Triton T=1024 parity passed. Starting closed C only.", flush=True)
    result = subprocess.run(cmd, cwd=ROOT, env=env)
    if result.returncode:
        if (out / "failure/pre_step.pt").is_file():
            print(f"[Phase 1] Stopped on a nonfinite step. Evidence: {out / 'failure'}", flush=True)
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

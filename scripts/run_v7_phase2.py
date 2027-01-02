"""V7 Phase 2A/2C. Train only new LR arms or replay one saved update with matched masks."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys

if __package__:
    from . import v7_suite, v7_phase2_report
    from .run_v7_phase1 import DIGESTS, ROOT
else:
    import v7_suite, v7_phase2_report
    from run_v7_phase1 import DIGESTS, ROOT

SCOPES = ("gamma", "feedback")
DEFAULT_MASKS = ("3:20", "3:21", "7:23", "7:22")
TARGET = 2200
TRAIN = ROOT / "scripts/train_base.py"
EVAL = ROOT / "scripts/eval_suite.py"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", choices=SCOPES, help="Default: both new LR arms")
    p.add_argument("--stop-at-step", type=int, default=TARGET,
                   help="End this run early, preserving the 2200-step schedule and resumable optimizer")
    p.add_argument("--diag-v7-every", type=int, default=20)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data_cache/general_code_mix_disjoint_150m_bpe")
    p.add_argument("--wiki-dir", type=Path, default=ROOT / "data_cache/wikitext103_bpe")
    p.add_argument("--out-root", type=Path, default=ROOT / "runs/v7_phase2")
    p.add_argument("--master-port", type=int, default=29544)
    p.add_argument("--skip-eval", action="store_true", help="Defer final ID/Wiki evaluation")
    p.add_argument("--replay", type=Path, help="A Phase 2 step_XXXXXX or failure directory")
    p.add_argument("--masks", nargs="+", help="Replay only, e.g. 3:20 3:21 7:23 7:22. Clean is automatic.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if not 1 <= args.stop_at_step <= TARGET or args.diag_v7_every < 1:
        p.error("Invalid stopping step or diagnostic interval")
    if args.arms and len(set(args.arms)) != len(args.arms):
        p.error("Duplicate training arm")
    if args.replay and (args.arms or args.stop_at_step != TARGET):
        p.error("Replay uses the saved optimizer and step. Omit --arms and --stop-at-step.")
    if args.masks and not args.replay:
        p.error("Feedback masks are only valid on saved replays")
    for key in ("data_dir", "wiki_dir", "out_root", "replay"):
        path = getattr(args, key)
        if path:
            setattr(args, key, path.resolve())
    return args


def _validate_data(data):
    v7_suite.validate_shards(data, "general_code_mix")
    meta = v7_suite.read_result(data / "meta.json")
    if meta["tokenizer"] != "tiktoken-gpt2" or meta["vocab_size"] != 50304:
        raise ValueError("Expected the original GPT-2 data with padded vocabulary 50304")
    for split, expected in DIGESTS.items():
        if v7_suite.file_digest(data / f"{split}.bin") != expected:
            raise ValueError(f"{split}.bin differs from the Phase 1 data")


def _require_backend():
    import torch
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from holonomy_lm.triton_gauge_kernel import is_triton_prefix_enabled
    if torch.cuda.device_count() < 4 or not is_triton_prefix_enabled(torch.empty(1, 2, 1, 6, device="cuda")):
        raise RuntimeError("Phase 2 requires four visible GPUs with Triton enabled")


def _command(args, scope, folder):
    # Keep stop-at-step and the rendezvous port out of the experiment ID so
    # that a 400-step diagnostic run can continue at 401 with the same schedule.
    return [str(TRAIN), "--arch", "v7_closed_c", "--preset", "small", "--data-dir", str(args.data_dir),
            "--seq-len", "1024", "--eval-lengths", "512", "1024", "2048", "4096", "--batch-size", "8",
            "--grad-accum", "2", "--seed", "42", "--steps", str(TARGET), "--eval-every", "1100",
            "--lr", "6e-4", "--wilson-weight", "0", "--ponder-weight", "0", "--bf16",
            "--v7-lr-scope", scope, "--v7-lr-scale", "0.1", "--diag-v7-every", str(args.diag_v7_every),
            "--v7-save-steps", "180", "260", "340", "360", "380", "--out-dir", str(folder)]


def _replay_jobs(args):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from holonomy_lm.v7_block_intervention import parse_block_spec
    bundle = args.replay
    manifest = v7_suite.read_result(bundle / "manifest.json")
    scope = manifest.get("scope")
    if (scope not in SCOPES or manifest.get("scale") != 0.1 or manifest.get("world_size") != 4
            or manifest.get("mask") != "clean" or not 1 <= manifest.get("step", 0) <= TARGET):
        raise ValueError("Expected an unmasked Phase 2 training bundle")
    paths = [bundle / "pre_step.pt", *(bundle / f"rank_{r:03d}.pt" for r in range(4))]
    if any(not path.is_file() or not path.stat().st_size for path in paths):
        raise ValueError(f"Incomplete replay bundle in {bundle}")
    fingerprint = "".join(v7_suite.file_digest(path) for path in paths)
    root = args.out_root / "paired" / f"{scope}_step_{manifest['step']:06d}"
    jobs = []
    for spec in ["clean", *(args.masks or DEFAULT_MASKS)]:
        pairs = sorted(parse_block_spec(spec))
        if any(layer not in (3, 7) or block >= 24 for layer, block in pairs):
            raise ValueError(f"Out of range for V7-C small: {spec}")
        label = "__".join(f"L{layer}_n{block}" for layer, block in pairs) or "clean"
        folder = root / label
        if any(folder == job[0] for job in jobs):
            raise ValueError(f"Duplicate replay arm: {label}")
        command = _command(args, scope, folder)
        command += ["--diag-replay", str(bundle), "--v7-mask", spec]
        jobs.append((folder, command, fingerprint))
    return root, jobs


def _status(folder, run_id, target, replay):
    """Refuse to overwrite partial, stale or failed evidence."""
    if not folder.exists() or not any(folder.iterdir()):
        return "start"
    summary = v7_suite.read_result(folder / "phase2_summary.json")
    if not summary or summary.get("run_id") != run_id:
        raise ValueError(f"Existing evidence does not match this run: {folder}")
    if summary.get("reason") == "nonfinite":
        return "failed"
    if v7_phase2_report._run(folder)["status"] != summary["reason"]:
        raise ValueError(f"Missing or inconsistent rank evidence: {folder}")
    if replay:
        if summary.get("reason") != "replayed":
            raise ValueError(f"Incomplete replay: {folder}")
        return "skip"
    progress = v7_suite.read_result(folder / "phase2_progress.json")
    saved = folder / "base_latest.pt"
    if (progress.get("run_id") != run_id or progress.get("step") != summary.get("step")
            or summary.get("reason") not in ("complete", "stop_at_step")
            or not saved.is_file() or progress.get("checkpoint_sha256") != v7_suite.file_digest(saved)):
        raise ValueError(f"No matching, verified continuation checkpoint in {folder}")
    return "skip" if progress["step"] >= target else "resume"


def _eval_commands(args, folder):
    common = [sys.executable, str(EVAL), "--mode", "base_eval", "--ckpt", str(folder / "base_latest.pt")]
    for name, data, lengths, batch, count in (
        ("disjoint_id64", args.data_dir, ["512", "1024", "2048", "4096"], 4, 64),
        ("zeroshot_wiki128", args.wiki_dir, ["1024", "4096"], 2, 128),
    ):
        yield [*common, "--data-dir", str(data), "--eval-lengths", *lengths,
               "--batch-size", str(batch), "--eval-batches", str(count), "--bf16", "--device", "cuda",
               "--out", str(folder / f"eval_{name}.json")]


def main(argv=None):
    args = parse_args(argv)
    if args.replay:
        root, jobs = _replay_jobs(args)
    else:
        root = args.out_root
        jobs = [(root / scope, _command(args, scope, root / scope), "") for scope in (args.arms or SCOPES)]
    evaluate = not args.replay and not args.skip_eval and args.stop_at_step == TARGET
    env = dict(os.environ, OMP_NUM_THREADS="4", NCCL_DEBUG="WARN", PYTHONUNBUFFERED="1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    launch = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=4",
              f"--master_port={args.master_port}"]
    if not args.dry_run:
        _validate_data(args.data_dir)
    failures = []
    checked_gpu = False
    for folder, command, fingerprint in jobs:
        if args.dry_run:
            print(shlex.join([*launch, *command] + ([] if args.replay else ["--stop-at-step", str(args.stop_at_step)])))
            if evaluate:
                for ev in _eval_commands(args, folder):
                    print(shlex.join(ev))
            continue
        run_id = hashlib.sha256((v7_suite.job_id(command) + fingerprint).encode()).hexdigest()
        status = _status(folder, run_id, args.stop_at_step, bool(args.replay))
        print(f"[{status}] {folder}", flush=True)
        if status in ("start", "resume"):
            if not checked_gpu:
                _require_backend()
                checked_gpu = True
            cmd = [*launch, *command, "--run-id", run_id]
            if not args.replay:
                cmd += ["--stop-at-step", str(args.stop_at_step)]
            if status == "resume":
                cmd += ["--resume", str(folder / "base_latest.pt")]
            result = subprocess.run(cmd, cwd=ROOT, env=env)
            if result.returncode:
                failures.append(folder)
                continue
            status = _status(folder, run_id, args.stop_at_step, bool(args.replay))
        if status != "skip":
            failures.append(folder)
            continue
        if evaluate:
            for ev in _eval_commands(args, folder):
                if ev[ev.index("--data-dir") + 1] == str(args.wiki_dir):
                    try:
                        v7_suite.validate_shards(args.wiki_dir, "wikitext103_val")
                    except (OSError, ValueError) as exc:
                        print(f"[Wiki unavailable] {exc}", file=sys.stderr)
                        failures.append(folder)
                        continue
                result = subprocess.run([sys.executable, str(ROOT / "scripts/v7_suite.py"), "run", *ev],
                                        cwd=ROOT, env=env)
                if result.returncode:
                    failures.append(folder)
    if not args.dry_run:
        if root.is_dir():
            report = v7_phase2_report.write_report(root, replay=bool(args.replay))
            for folder, _, _ in jobs:
                if report["runs"].get(folder.name, {}).get("status", "missing") in ("incomplete", "unpaired", "missing"):
                    failures.append(folder)
        if failures:
            raise SystemExit(f"Check Phase 2 evidence in {failures}")


if __name__ == "__main__":
    main()

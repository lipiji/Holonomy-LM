"""Isolated short-length V7 Arena experiments. Never schedules LM or the L=8 training suite."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

if __package__:
    from . import v7_suite
else:
    import v7_suite

ARENA = Path(__file__).resolve().with_name("run_state_arena.py")
ARCHS = {"A": "v7_open_a", "B": "v7_framefree_b", "C": "v7_closed_c", "C0": "v7_closed_c_g0"}
TASKS = ["cond_a5", "dyn_alias_quad"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--courses", nargs="+", choices=["1", "2", "4", "mix"], default=["1", "2", "4"])
    p.add_argument("--archs", nargs="+", choices=ARCHS, default=["A", "C"])
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--preset", choices=["nano", "tiny"], default="tiny")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--out-root", type=Path, default=Path("runs/v7_phase3"))
    p.add_argument("--dry-run", action="store_true", help="Print all selected commands without writing files")
    args = p.parse_args(argv)
    for name in ("courses", "archs", "tasks", "seeds"):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            p.error(f"--{name} must not contain duplicates")
    if min(args.steps, args.batch_size, args.eval_batches) < 1 or not (math.isfinite(args.lr) and args.lr > 0):
        p.error("steps, batch-size, eval-batches and lr must be positive and finite")
    return args


def make_jobs(args):
    common = [sys.executable, "-B", str(ARENA), "--preset", args.preset,
              "--steps", str(args.steps), "--batch-size", str(args.batch_size),
              "--eval-batches", str(args.eval_batches), "--lr", str(args.lr),
              "--align-v7-init", "--wilson-weight", "0", "--ponder-weight", "0", "--device", args.device]
    if args.device == "cuda":
        common.append("--bf16")
    # Selection (which seeds, courses, tasks and architectures) is deliberately
    # excluded from the shared directory so that expanding a sweep reuses jobs.
    folder = args.out_root.resolve() / f"{args.preset}_{args.device}_{v7_suite.job_id(common)[:12]}"
    jobs = {}
    for course, task, arch, seed in itertools.product(args.courses, args.tasks, args.archs, args.seeds):
        path = folder / f"train_{course}" / f"{task}_{arch}_seed{seed}.json"
        jobs[path] = [*common, "--course", course, "--task", task, "--archs", ARCHS[arch],
                      "--seed", str(seed), "--out", str(path)]
    return folder, jobs


def _devices(device):
    if device == "cpu":
        return [None]
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is None:
        import torch
        devices = [str(i) for i in range(torch.cuda.device_count())]
    else:
        devices = [d.strip() for d in visible.split(",") if d.strip()]
    if not devices or "-1" in devices or len(set(devices)) != len(devices):
        raise ValueError("Expected one or more distinct, visible CUDA devices")
    return devices


def _run_lane(device, lane):
    env = os.environ.copy()
    if device is not None:
        env["CUDA_VISIBLE_DEVICES"] = device
    for path, command in lane:
        print(f"[{device if device is not None else 'cpu'}] {path}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        log = path.with_suffix(".log")
        with log.open("a", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, "-B", v7_suite.__file__, "run", *command],
                                    env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Phase 3 failed. Check {log}")


def _stats(values):
    values = [v for v in values if v is not None]
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "std": statistics.stdev(values) if len(values) >= 2 else None}


def aggregate(results):
    """Each seed has equal weight. Undefined flip rates are never treated as zeros."""
    groups = {}
    for result in results:
        task = result["task"]
        arch, = result["archs"]
        task_info = result["tasks"][task]
        data = task_info["archs"][arch]
        for length in task_info["eval_lengths"]:
            key = (result["course"], task, arch, length)
            seeds = groups.setdefault(key, {})
            if result["seed"] in seeds:
                raise ValueError(f"Duplicate seed {result['seed']} for {key}")
            L = str(length)
            metrics = {"eval_acc_pct": data["eval_acc_pct"][L], "end_acc_pct": data["end_acc_pct"][L]}
            if task == "dyn_alias_quad":
                metrics["quadruplet_em_pct"] = data["quadruplet_em_pct"][L]
            metrics.update(data["causal_interventions"].get(L, {}))
            metrics.update(data["v7_geom_by_length"].get(L, {}))
            seeds[result["seed"]] = metrics
    rows = []
    for (course, task, arch, length), seeds in groups.items():
        keys = next(iter(seeds.values())).keys()
        metrics = {k: _stats([values[k] for values in seeds.values()]) for k in keys}
        totals = {k: sum(values[k] for values in seeds.values()) for k in keys
                  if k.endswith("_count") or k == "n_samples"}
        rows.append(dict(course=course, task=task, arch=arch, length=length, seeds=list(seeds),
                         metrics=metrics, totals=totals))
    return rows


def markdown(rows):
    lines = ["# V7 Phase 3", "", f"Seeds: {rows[0]['seeds']}. Mean ± sample SD (valid seeds).",
             "N/A = unavailable. Quadruplets require at least two operations.",
             "Flip rates condition on clean exact matches. Counts are summed across seeds.", "",
             "|Train|Task|Arch|Eval L|Query %|End EM %|Quad EM %|Alignment|",
             "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        values = row["metrics"]
        prefix = [row[k] for k in ("course", "task", "arch", "length")]
        cells = [_format(values.get(k)) for k in ("eval_acc_pct", "end_acc_pct", "quadruplet_em_pct", "compat_alignment")]
        lines.append("|" + "|".join(map(str, prefix + cells)) + "|")
    if any("clean_em_pct" in row["metrics"] for row in rows):
        lines.extend(["", "## cond_a5 interventions", "",
                      "|Train|Arch|Eval L|Clean hits / total|Clean %|γ=0 %|I %|Same %|Opp. orig %|Opp. target %|Same flip %|Opp. flip %|Gap pp|",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|"])
        for row in rows:
            if "clean_em_pct" not in row["metrics"]:
                continue
            total = row["totals"]
            cells = [row["course"], row["arch"], row["length"], f"{total['clean_correct_count']} / {total['n_samples']}"]
            for key in ("clean_em_pct", "zero_gamma_em_pct", "identity_frame_em_pct", "same_cond_swap_em_pct",
                        "counter_cond_orig_em_pct", "counter_cond_target_em_pct", "same_cond_flip_em_pct",
                        "counter_cond_flip_em_pct", "flip_gap_pp"):
                cells.append(_format(row["metrics"].get(key)))
            lines.append("|" + "|".join(map(str, cells)) + "|")
    return "\n".join(lines) + "\n"


def _format(stat):
    if not stat or not stat["n"]:
        return "N/A"
    sd = f" ± {stat['std']:.4g}" if stat["std"] is not None else ""
    return f"{stat['mean']:.4g}{sd} ({stat['n']})"


def main(argv=None):
    args = parse_args(argv)
    folder, jobs = make_jobs(args)
    if args.dry_run:
        for command in jobs.values():
            print(subprocess.list2cmdline(command))
        return

    devices = _devices(args.device)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for course in args.courses:
            batch = [(p, cmd) for p, cmd in jobs.items() if p.parent.name == f"train_{course}"]
            futures = [pool.submit(_run_lane, device, batch[i::len(devices)]) for i, device in enumerate(devices)]
            for future in futures:
                future.result()

    results = []
    for path, cmd in jobs.items():
        result = v7_suite.read_result(path)
        if result.get("run_id") != v7_suite.job_id(cmd):
            raise RuntimeError(f"Missing or stale Phase 3 result: {path}")
        results.append(result)
    rows = aggregate(results)
    name = "_".join("-".join(map(str, group)) for group in (args.courses, args.tasks, args.archs, args.seeds))
    report = folder / f"summary_{name}"
    summary = {"config": vars(args), "jobs": [str(p.relative_to(folder)) for p in jobs], "rows": rows}
    report.with_suffix(".json").write_text(json.dumps(summary, indent=2, default=str, allow_nan=False), encoding="utf-8")
    report.with_suffix(".md").write_text(markdown(rows), encoding="utf-8")
    print(f"Phase 3 report: {report}.{{json,md}}")


if __name__ == "__main__":
    main()

"""Read-only pre-update V7-C scan analysis on one CPU/GPU. No torchrun or training data."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from holonomy_lm.offline.analysis import measure_scan, summarize
from holonomy_lm.offline.bundle import OfflineBundle
from holonomy_lm.offline.products import permutation_indices
from holonomy_lm.offline.report import write_overview
from holonomy_lm.triton_gauge_kernel import is_triton_prefix_enabled, triton


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=ROOT / "runs/v7_phase2",
                        help="Phase 2 output root, arm, checkpoints directory or one trusted bundle")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/v7_offline")
    parser.add_argument("--arms", nargs="+", choices=("gamma", "feedback"))
    parser.add_argument("--steps", nargs="+", type=int)
    parser.add_argument("--ranks", nargs="+", type=int, help="Saved ranks to replay locally (default all)")
    parser.add_argument("--lengths", nargs="+", type=int, help="Prefix lengths; full scan always included")
    parser.add_argument("--shuffles", type=int, default=32, help="Shared permutations per prefix")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gamma-eps", type=float, default=0.01)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--dry-run", action="store_true", help="List bundles without loading models or writing output")
    args = parser.parse_args(argv)
    args.source, args.out = args.source.resolve(), args.out.resolve()
    if (args.shuffles < 1 or not 0 <= args.seed < 2**32 or not math.isfinite(args.gamma_eps)
            or args.gamma_eps < 0):
        parser.error("Use positive --shuffles, a nonnegative 32-bit --seed and finite nonnegative --gamma-eps")
    for name, lower in (("steps", 1), ("lengths", 1), ("ranks", 0)):
        seq = getattr(args, name)
        if seq and (len(seq) != len(set(seq)) or min(seq) < lower):
            parser.error(f"--{name} requires distinct integers >= {lower}")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        parser.error("Run once with python on one device; saved ranks are replayed sequentially")
    return args


def _discover(args):
    src = args.source
    if (args.out.is_relative_to(src) or src.is_relative_to(args.out)
            or any((p / "pre_step.pt").exists() or (p / "phase2_progress.json").exists()
                   or (p.name == "checkpoints" and any(p.glob("step_*/manifest.json")))
                   for p in (args.out, *args.out.parents))):
        raise ValueError("Choose a separate --out outside the training and checkpoint directories")
    # A standalone step can be copied elsewhere. Never replace another job's report.
    if ((args.out / "summary.md").exists() or (args.out / "blocks.csv").exists()) and not (
            args.out / ".v7_offline").is_file():
        raise ValueError("Choose a separate --out without unrelated reports")
    if (src / "manifest.json").is_file():
        paths = [src]
    else:
        paths = sorted(path.resolve() for pattern in ("*/checkpoints/step_*", "checkpoints/step_*", "step_*")
                       for path in src.glob(pattern) if path.is_dir())
    selected = {}
    for folder in paths:
        meta = folder / "manifest.json"
        if not meta.is_file():
            print(f"[skip] No completed manifest in {folder}", file=sys.stderr)
            continue
        info = json.loads(meta.read_text(encoding="utf-8"))
        arm, step = info["scope"], info["step"]
        if (arm not in ("gamma", "feedback") or type(step) is not int or step < 1 or info["mask"] != "clean"
                or type(info.get("world_size")) is not int or info["world_size"] < 1):
            raise ValueError(f"Invalid or masked source: {folder}")
        if (args.arms and arm not in args.arms) or (args.steps and step not in args.steps):
            continue
        if (arm, step) in selected:
            raise ValueError(f"Ambiguous duplicate source for {arm} step {step}")
        if args.out.is_relative_to(folder) or folder.is_relative_to(args.out):
            raise ValueError("Choose a separate --out outside the input bundle")
        required = [meta, folder / "pre_step.pt",
                    *(folder / f"rank_{r:03d}.pt" for r in range(info["world_size"]))]
        for file in required:
            if not file.is_file() or not file.stat().st_size:
                raise ValueError(f"Missing or empty bundle file: {file}")
        if args.ranks and max(args.ranks) >= info["world_size"]:
            raise ValueError(f"Invalid rank selection for {folder}")
        selected[arm, step] = folder, info, required
    if not selected:
        raise ValueError(f"No matching Phase 2C bundles under {src}. Use a Phase 2 root or step_XXXXXX.")
    arms = args.arms or sorted({a for a, _ in selected})
    for arm in arms:
        found = {s for a, s in selected if a == arm}
        if not found or set(args.steps or []) - found:
            raise ValueError(f"Missing requested steps for {arm}, available: {sorted(found)}")
    return [selected[key] for key in sorted(selected)]


def _recorded(folder, info, ranks):
    """Only use corresponding original clean logs; a copied standalone bundle works without them."""
    observed = {}
    parent = folder.parent.parent if folder.parent.name == "checkpoints" else folder.parent
    for rank in ranks:
        log = parent / f"metrics.rank{rank}.jsonl"
        if not log.is_file():
            continue
        with log.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if not line.endswith("\n"):  # a running job may still be appending this record
                        print(f"[skip] Incomplete last line in {log}", file=sys.stderr)
                        break
                    raise
                if (row.get("step") != info["step"] or row.get("rank") != rank
                        or row.get("run_id") != info["run_id"] or row.get("mask") != "clean"
                        or row.get("scope") != info["scope"] or row.get("diag_replay")):
                    continue
                for scan in row["layers"]:
                    for block in scan.get("blocks", []):
                        value = block["ftle_max"]
                        if isinstance(value, (float, int)) and math.isfinite(value):
                            observed[rank, scan["micro"], scan["layer"], block["n"]] = value
                break
    return observed


def _options(args, device):
    # Include both the analysis modules and the unmodified forward implementation.
    source = ROOT / "holonomy_lm"
    files = [Path(__file__), *sorted(source.glob("*.py")), *sorted((source / "offline").glob("*.py"))]
    code = hashlib.sha256("".join(_digest(p) for p in files).encode()).hexdigest()
    cuda = device.type == "cuda"
    return dict(shuffles=args.shuffles, seed=args.seed, gamma_eps=args.gamma_eps,
                lengths=sorted(args.lengths) if args.lengths else None,
                device=str(device), torch=str(torch.__version__), code=code,
                gpu=torch.cuda.get_device_name(device) if cuda else None,
                triton_enabled=is_triton_prefix_enabled(torch.empty(1, 2, 1, 6, device=device)),
                triton_version=getattr(triton, "__version__", None) if cuda else None,
                triton_flags=[os.getenv(k, "0") for k in ("HOLONOMY_NO_TRITON", "HOLONOMY_DISABLE_TRITON")])


def _analyze(folder, info, files, args, opts, device):
    ranks = sorted(args.ranks) if args.ranks else list(range(info["world_size"]))
    recorded = _recorded(folder, info, ranks)
    hashes = {f.name: _digest(f) for f in files}
    key = hashlib.sha256(json.dumps([hashes, ranks, sorted(recorded.items()), opts],
                                    sort_keys=True).encode()).hexdigest()
    dest = args.out / f"{info['scope']}_step_{info['step']:06d}_{key[:12]}"
    if dest.exists():
        result = json.loads((dest / "summary.json").read_text(encoding="utf-8"))
        outputs = {"trace_sha256": "trajectories.jsonl.gz", "permutations_sha256": "permutations.json"}
        intact = all((dest / name).is_file() and result.get(field) == _digest(dest / name)
                     for field, name in outputs.items())
        if result.get("key") != key or not intact:
            raise ValueError(f"Invalid cached analysis in {dest}; choose another --out")
        print(f"[reuse] {dest}", flush=True)
        return result

    bundle = OfflineBundle(folder, device)
    total = bundle.info["seq_len"]
    lengths = sorted(set(opts["lengths"] or [n for n in (64, 128, 256, 512) if n < total]) | {total})
    if max(lengths) > total:
        raise ValueError(f"Requested prefix longer than recorded length {total}")
    print(f"[forward] {folder} ranks={ranks} lengths={lengths} device={device}", flush=True)
    rows, errors = [], []
    for rank, micro, layer, data in bundle.scans(ranks):
        part = measure_scan(data, lengths, repeats=args.shuffles, seed=args.seed, gamma_eps=args.gamma_eps)
        replay_max = {}
        for row in part:
            row.update(rank=rank, micro=micro, layer=layer)
            if row["length"] == total:
                n = row["block"]
                replay_max[n] = max(replay_max.get(n, -math.inf), row["ftle"])
        for n, value in replay_max.items():
            observed = recorded.get((rank, micro, layer, n))
            if observed is not None:
                errors.append(abs(value - observed))
        rows.extend(part)
        print(f"  rank={rank} micro={micro} layer={layer} trajectories={len(part)//len(lengths)}", flush=True)
    expected = (len(ranks) * bundle.info["grad_accum"] * len(bundle.info["layers"]) *
                bundle.info["batch_size"] * bundle.info["blocks"] * len(lengths))
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} prefix records, got {len(rows)}")

    with TemporaryDirectory(dir=args.out) as temp:
        stage = Path(temp) / dest.name
        stage.mkdir()
        trace = stage / "trajectories.jsonl.gz"
        with gzip.open(trace, "wt", encoding="utf-8", compresslevel=3) as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        permutations = {n: permutation_indices(n, args.shuffles, args.seed).tolist() for n in lengths}
        orders = stage / "permutations.json"
        orders.write_text(json.dumps(permutations), encoding="utf-8")
        result = dict(info=bundle.info, source=str(folder), directory=dest.name, key=key,
                      options=opts, inputs=hashes, trace_sha256=_digest(trace), permutations_sha256=_digest(orders),
                      ranks=ranks, lengths=lengths, rows=len(rows), blocks=summarize(rows),
                      matched_blocks=len(errors), training_max_error=max(errors, default=None),
                      reference_max_error=max(r["reference_abs_error"] for r in rows if r["length"] == total))
        (stage / "summary.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        stage.rename(dest)
    return result


def main(argv=None):
    args = _parse(argv)
    jobs = _discover(args)
    if args.dry_run:
        for folder, info, _ in jobs:
            print(f"{info['scope']} step={info['step']} world={info['world_size']} {folder}")
        return
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    options = _options(args, device)
    args.out.mkdir(parents=True, exist_ok=True)
    results = [_analyze(*job, args, options, device) for job in jobs]
    (args.out / ".v7_offline").touch()
    write_overview(args.out, results)
    print(f"[done] {args.out / 'summary.md'}")


if __name__ == "__main__":
    main()

"""Read-only comparison of V7-C training traces or paired one-step replays."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from itertools import zip_longest
import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
EVALS = ("disjoint_id64", "zeroshot_wiki128")


def _number(x):
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _step(records):
    # CE is local to each rank. Gradients have already been reduced by DDP.
    ce = [r.get("ce_loss") for r in records]
    peak, blocks = {}, {}
    for r in records:
        for layer in r["layers"]:
            site = dict(rank=r["rank"], layer=layer["layer"], micro=layer["micro"])
            adj = _number(layer["max_abs"].get("adjoint"))
            if adj is not None and adj > peak.get("adjoint", -1):
                b, t, n = layer["location"]["adjoint"]
                peak = dict(**site, sample=b, t=t, n=n, adjoint=adj,
                            ftle=_number(layer["at_adjoint"].get("ftle")))
            for block in layer.get("blocks", []):
                key = f"{layer['layer']}:{block['n']}"
                value = _number(block.get("adjoint_max"))
                if value is not None and value > blocks.get(key, {}).get("adjoint", -1):
                    blocks[key] = dict(**site, n=block["n"], adjoint=value,
                                       at_adjoint=block["at_adjoint"])
    master = records[0]
    return dict(step=master["step"],
                ce=sum(ce) / len(ce) if all(_number(x) is not None for x in ce) else None,
                grad_norm_fp64=_number(master.get("grad_norm_fp64")),
                peak=peak, blocks=blocks, layer_updates=master.get("layer_updates", {}))


def _run(folder, *, archived=False):
    info = _load(folder / ("phase1_summary.json" if archived else "phase2_summary.json"))
    run = {"summary": info, "status": info.get("reason", "missing"), "steps": []}
    if not info:
        return run
    n = info["world_size"]
    paths = [folder / f"metrics.rank{rank}.jsonl" for rank in range(n)]
    if not all(path.is_file() for path in paths):
        run["status"] = "incomplete"
        return run
    # Process one step at a time. Do not average partial or misaligned rank sets.
    with ExitStack() as stack:
        streams = [stack.enter_context(p.open(encoding="utf-8")) for p in paths]
        for lines in zip_longest(*streams):
            try:
                rows = [json.loads(s) for s in lines if s]
            except json.JSONDecodeError:
                run["status"] = "incomplete"
                break
            if ([r["rank"] for r in rows] != list(range(n)) or len({r["step"] for r in rows}) != 1
                    or (run["steps"] and rows[0]["step"] <= run["steps"][-1]["step"])):
                run["status"] = "incomplete"
                break
            if any(r.get("reason") == "nonfinite" for r in rows):
                run["status"] = "nonfinite"
                break
            row = _step(rows)
            if row["ce"] is None or row["grad_norm_fp64"] is None:
                run["status"] = "nonfinite"
                break
            run["steps"].append(row)
    if run["status"] != "nonfinite" and (not run["steps"] or run["steps"][-1]["step"] != info["step"]):
        run["status"] = "incomplete"
    return run


def _eval(folder):
    out = {}
    for key in EVALS:
        result = _load(folder / f"eval_{key}.json")
        if result.get("checkpoint_step") == 2200:
            out[key] = {length: _number(ppl) for length, ppl in result["ood_ppls"].items()}
    return out


def _fmt(x):
    return f"{x:.6g}" if _number(x) is not None else "N/A"


def _markdown(report):
    replay = report["replay"]
    reference = "clean" if replay else "C-Exact"
    lines = ["# V7 Phase 2C replay" if replay else "# V7 Phase 2A / 2C", "",
             f"ΔCE compares the same step against {reference}. Training CE averages all ranks.",
             "FTLE follows the peak adjoint's sample and block. Only finite logged steps are listed.",
             "Sites use rank / layer / microbatch / sample / token / block.", ""]
    for name, run in report["runs"].items():
        info = run["summary"]
        lines += [f"## {name} — {run['status']} (step {info.get('step', 'N/A')})", ""]
        if run["status"] == "nonfinite":
            lines += [f"Nonfinite at {info.get('stage', 'unknown')} stage. Failed step excluded.", ""]
        if not run["steps"]:
            continue
        lines += ["|Step|CE|ΔCE|Grad norm FP64|Peak adjoint|Site|FTLE at peak|L3 n20|L7 n23|L3 ΔW/W|L7 ΔW/W|",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in run["steps"]:
            p = s["peak"]
            site = "/".join(str(p[k]) for k in ("rank", "layer", "micro", "sample", "t", "n")) if p else "N/A"
            hot = [s["blocks"].get(k, {}).get("adjoint") for k in ("3:20", "7:23")]
            upd = [s["layer_updates"].get(k, {}).get("relative_update") for k in ("L3", "L7")]
            values = [s["ce"], s.get("delta_ce"), s["grad_norm_fp64"], p.get("adjoint")]
            lines.append("|" + "|".join([str(s["step"]), *map(_fmt, values), site,
                                          *map(_fmt, [p.get("ftle"), *hot, *upd])]) + "|")
        lines.append("")
    if replay:
        lines += ["## Peak adjoints by intervention target", "",
                  "|Run|Block|Clean peak|Replay peak|Δ norm FP64|",
                  "|---|---|---|---|---|"]
        clean = report["runs"]["clean"]["steps"]
        for name, run in report["runs"].items():
            if name == "clean" or run["status"] != "replayed" or not run["steps"] or not clean:
                continue
            for key in run["summary"]["mask"].split(","):
                branch = run["steps"][-1]
                values = [s["blocks"].get(key.strip(), {}).get("adjoint") for s in (clean[-1], branch)]
                lines.append(f"|{name}|{key}|{_fmt(values[0])}|{_fmt(values[1])}|"
                             f"{_fmt(branch.get('delta_grad_norm_fp64'))}|")
    else:
        lines += ["## Checkpoint PPL at step 2200", "", "|Run|Dataset|512|1024|2048|4096|",
                  "|---|---|---|---|---|---|"]
        for name, results in report["ppl"].items():
            for key in EVALS:
                cols = [_fmt(results.get(key, {}).get(str(t))) for t in (512, 1024, 2048, 4096)]
                lines.append("|" + "|".join([name, key, *cols]) + "|")
    return "\n".join(lines) + "\n"


def write_report(root: Path, *, replay=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if replay:
        reference = "clean"
        names = [reference, *(p.name for p in sorted(root.iterdir()) if p.name != reference and
                              (p / "phase2_summary.json").is_file())]
        runs = {name: _run(root / name) for name in names}
        ppl = {}
    else:
        reference = "C-Exact"
        runs = {reference: _run(RESULTS / "exp_v7_phase1/closed_c", archived=True)}
        abc = RESULTS / "exp_v7_abc_part1"
        ppl = {"A": _eval(abc / "lm_small_v7_open_a"), "B": _eval(abc / "lm_small_v7_framefree_b")}
        for name in ("gamma", "feedback"):
            run = runs[name] = _run(root / name)
            ppl[name] = _eval(root / name) if run["status"] == "complete" and run["summary"]["step"] == 2200 else {}
    baseline = {s["step"]: s for s in runs[reference]["steps"]}
    for name, run in runs.items():
        if replay and name != reference:
            info = runs[reference]["summary"]
            fields = ("diag_replay", "step", "scope", "scale", "world_size", "seed")
            if (runs[reference]["status"] != "replayed" or info.get("mask") != "clean"
                    or not info.get("diag_replay") or not run["summary"].get("mask")
                    or any(info.get(k) != run["summary"].get(k) for k in fields)):
                if run["status"] == "replayed":
                    run["status"] = "unpaired"
                continue
        for s in run["steps"]:
            ref = baseline.get(s["step"])
            if ref and name != reference:
                s["delta_ce"] = s["ce"] - ref["ce"]
                s["delta_grad_norm_fp64"] = s["grad_norm_fp64"] - ref["grad_norm_fp64"]
    report = dict(replay=replay, runs=runs, ppl=ppl)
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (root / "summary.md").write_text(_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    write_report(args.root, replay=args.replay)

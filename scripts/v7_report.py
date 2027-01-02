"""Assemble only the stages checked by the current V7 suite invocation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ARCHS = ("v7_open_a", "v7_framefree_b", "v7_closed_c", "v7_closed_c_g0")
TASKS = ("cond_a5", "dyn_alias_quad", "mqar_overwrite", "var_exec_blind_short")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def table(title, columns, rows):
    if not rows:
        return []
    return [title, "", "| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns),
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def pct(value):
    return "N/A" if value is None else f"{value:.2f}%"


def causal_row(arch, length, ci):
    columns = ("clean_em_pct", "zero_gamma_em_pct", "identity_frame_em_pct", "same_cond_swap_em_pct",
               "counter_cond_orig_em_pct", "counter_cond_target_em_pct", "same_cond_flip_em_pct",
               "counter_cond_flip_em_pct")
    gap = ci.get("flip_gap_pp")
    return [arch, length, f"{ci['clean_correct_count']}/{ci['n_samples']}",
            *(pct(ci.get(k)) for k in columns), "N/A" if gap is None else f"{gap:+.2f}"]


def geometry(rows):
    data = []
    for arch, g in rows:
        if g:
            data.append([arch, *(f"{g[k]:.4f}" for k in ("compat_ratio", "compat_ratio_rand", "compat_alignment")),
                         pct(100 * g["diffeo_exact_frac"]), pct(100 * g["goldilocks_frac"]),
                         f"{g['jacobian_mean']:.4f} ± {g['jacobian_std']:.4f}", f"{g['gamma_abs_mean']:.4f}"])
    return table("#### Geometry", ["Arch", "Compatibility", "Random", "Gap", "Diffeo", "Goldilocks",
                                  "J (mean ± std)", "Mean abs gamma"], data)


def arena_report(root: Path):
    merged = {"tasks": {}}
    lines = ["## Mechanism Arena", "",
             "A is the width-matched open-loop control. Zero feedback recovers A with shared weights. "
             "The stock V6.2 preset can have a different FFN width.", "",
             "End EM requires all terminal queries correct. Quad EM uses four distinct states with "
             "verified XOR branch outcomes. Training time excludes evaluation.", ""]
    for task in TASKS:
        rows, interventions, stats = [], [], []
        for arch in ARCHS:
            result = load(root / "arena_parts" / f"{arch}__{task}.json")
            if not result:
                continue
            config = {k: result[k] for k in ("preset", "seed", "steps", "batch_size", "eval_batches")}
            if merged.setdefault("config", config) != config:
                raise ValueError("Cannot merge Arena results with different configurations")
            td = result["tasks"][task]
            dst = merged["tasks"].setdefault(task, {**td, "archs": {}})
            v = td["archs"][arch]
            dst["archs"][arch] = v
            stats.append((arch, v.get("v7_geom_stats")))
            for length in td["eval_lengths"]:
                key = str(length)
                metrics = ("eval_acc_pct", "end_acc_pct", "quadruplet_em_pct", "order_swap_em_pct")
                rows.append([arch, length, f"{v['params']:,}", v["d_ff"], v["v62_d_ff"], v["train_time_s"],
                             *(pct(v.get(k, {}).get(key)) for k in metrics)])
            for key, ci in v.get("causal_interventions", {}).items():
                interventions.append(causal_row(arch, key, ci))
        lines += table(f"### {task}", ["Arch", "L", "Params", "FFN", "V6.2 FFN", "Train s", "Acc", "End EM",
                                      "Quad EM", "Swap EM"], rows)
        if interventions:
            lines.extend(["#### Read-port interventions", "",
                          "Both flip rates use only clean-correct episodes. Gap = opposite minus same (percentage points). "
                          "Target EM scores all episodes after the opposite swap. N/A means unmeasured or no eligible episodes.", ""])
            lines += table("Paired results", ["Arch", "L", "Eligible / total", "Clean EM", "Zero EM", "Identity EM",
                                             "Same orig EM", "Opposite orig EM", "Target EM", "Same flip",
                                             "Opposite flip", "Gap (pp)"], interventions)
        lines += geometry(stats)
    if "config" in merged:
        lines[2:2] = [" · ".join(f"{k}={v}" for k, v in merged["config"].items()), ""]
    (root / "arena_v7_merged.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return lines


def lm_report(root: Path, preset: str, archs, *, backfill=False, include_id=True):
    rows, stats, training = [], [], []
    for arch in archs:
        if backfill:
            folder = root / "base136_full_eval"
            id_result = load(folder / f"id64_{arch}.json") if include_id else {}
            wiki = load(folder / f"wiki128_{arch}.json")
        else:
            folder = root / f"lm_{preset}_{arch}"
            tr = load(folder / "base_results.json")
            id_result = load(folder / "eval_disjoint_id64.json")
            wiki = load(folder / "eval_zeroshot_wiki128.json")
            if not tr.get("completed") or tr["steps"] != tr["target_steps"] or any(
                x.get("checkpoint_step") != tr["steps"] or x.get("arch") != arch for x in (id_result, wiki)
            ):
                raise ValueError(f"{arch}: incomplete or mismatched training/evaluation")
            training.append([arch, f"{tr['params']:,}", tr["d_ff"], tr["v62_d_ff"], tr["seed"], tr["steps"],
                             f"{tr['history'][-1]['tok_s']:,.0f}", tr["peak_vram_mb"]])
            stats.append((arch, id_result.get("v7_geom_stats", {}).get("mean")))
        for split, result in (("ID", id_result), ("Wiki", wiki)):
            for key, count in result.get("eval_counts", {}).items():
                rows.append([arch, result["checkpoint_step"], split, key, result["ood_ppls"].get(key, "N/A"),
                             count["batches"], result["eval_batch_limit"], count["windows"], count["targets"]])
    title = "136M backfill" if backfill else f"Document-disjoint LM ({preset})"
    lines = [f"## {title}", ""]
    lines += table("Training", ["Arch", "Params", "FFN", "V6.2 FFN", "Seed", "Steps", "tok/s", "VRAM (MB)"], training)
    lines += table("Token-weighted perplexity", ["Arch", "Step", "Split", "L", "PPL", "Batches", "Limit",
                                               "Windows", "Scored tokens"], rows)
    return lines + geometry(stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("preset")
    parser.add_argument("--arena", type=int, required=True)
    parser.add_argument("--lm", type=int, required=True)
    parser.add_argument("--backfill", nargs="*", default=[])
    parser.add_argument("--backfill-id", type=int, default=0)
    args = parser.parse_args()
    lines = ["# Holonomy-LM V7-Continuous A / B / C", ""]
    if args.backfill:
        lines += lm_report(args.root, args.preset, args.backfill, backfill=True, include_id=args.backfill_id)
    if args.arena:
        lines += arena_report(args.root)
    if args.lm:
        lines += lm_report(args.root, args.preset, ARCHS[:3])
    if len(lines) > 2:
        report = args.root / "V7_ABC_REPORT.md"
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        print(f"Saved report to {report.resolve()}")


if __name__ == "__main__":
    main()

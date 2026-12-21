"""Aggregate all V3 Base, SFT, Curvature, Think-Depth, Test-Time Scaling, GSM8K, and Arena JSON reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    runs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "runs")
    base_rows = []
    sft_rows = []
    arena_files = sorted(runs_dir.rglob("arena_*.json"))

    for p in sorted(runs_dir.rglob("base_results.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        ev_p = p.parent / "eval_base.json"
        ev = json.loads(ev_p.read_text(encoding="utf-8")) if ev_p.exists() else {}
        base_rows.append((p.parent.name, d, ev))
    for p in sorted(runs_dir.rglob("sft_results.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        gsm_p = p.parent / "eval_sft_gsm8k.json"
        gsm = json.loads(gsm_p.read_text(encoding="utf-8")) if gsm_p.exists() else {}
        sft_rows.append((p.parent.name, d, gsm))

    lines = ["# Holonomy-LM V3.5 Experimental Comparison Summary\n"]

    if base_rows:
        lines.append("## 1. Base Pretraining Results\n")
        lines.append("| Run | Arch | Params | tok/s | VRAM (MB) | Wilson (Δ%) | Think (Hi/Lo) | TT-Scale (K=1→Max) | OOD PPLs |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        for name, d, ev in base_rows:
            ppls = ", ".join(f"L={k}:{v}" for k, v in d.get("val_ppls", {}).items())
            tps = d["history"][-1]["tok_s"] if d.get("history") else 0
            th_hi = ev.get("think_depth_high_curv", 0.0)
            th_lo = ev.get("think_depth_low_curv", 0.0)
            th_str = f"{th_hi:.2f}/{th_lo:.2f}" if th_hi > 0 else "—"

            w_val = d.get("val_wilson_curvature", 0.0)
            anom = ev.get("wilson_curvature_anomaly", {})
            if anom and anom.get("clean_mean_curvature", 0.0) > 1e-6:
                pct = 100.0 * anom["delta_curvature"] / anom["clean_mean_curvature"]
                w_str = f"{w_val:.4f} ({pct:+.1f}%)"
            else:
                w_str = f"{w_val:.4f}"

            tts = ev.get("test_time_scaling_ppl", {})
            if tts and "1" in tts:
                k_max = max(tts.keys(), key=lambda z: int(z))
                k_best = min(tts.keys(), key=lambda z: tts[z]["ppl"])
                tt_str = f"K1:{tts['1']['ppl']:.2f}→K{k_best}:{tts[k_best]['ppl']:.2f} (K{k_max}:{tts[k_max]['ppl']:.2f})"
            else:
                tt_str = "—"

            lines.append(
                f"| `{name}` | `{d['arch']}` | {d['params']:,} | {tps:,.0f} | "
                f"{d.get('peak_vram_mb', 0):.0f} | {w_str} | {th_str} | {tt_str} | {ppls} |"
            )
        lines.append("")

    if sft_rows:
        lines.append("## 2. Supervised Fine-Tuning (SFT) & GSM8K Results\n")
        lines.append("| Run | Arch | Params | Dataset | SFT Val PPL | GSM8K Val PPL | GSM8K TT (K=1→6) | GSM8K EM% | Val Wilson |")
        lines.append("| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
        for name, d, gsm in sft_rows:
            g_ppl = f"{gsm['val_ppl']:.2f}" if "val_ppl" in gsm else "—"
            g_em = f"{gsm['numeric_exact_match_pct']:.2f}%" if gsm.get("numeric_exact_match_pct") is not None else "—"
            tts = gsm.get("test_time_scaling_ppl", {})
            tt_str = f"{tts['1']['ppl']:.2f}→{tts['6']['ppl']:.2f}" if (tts and "1" in tts and "6" in tts) else "—"
            lines.append(
                f"| `{name}` | `{d['arch']}` | {d['params']:,} | `{d['sft_dataset']}` | "
                f"{d['val_ppl']:.2f} | {g_ppl} | {tt_str} | {g_em} | {d.get('val_wilson_curvature', 0):.4f} |"
            )
        lines.append("")

    for af in arena_files:
        ad = json.loads(af.read_text(encoding="utf-8"))
        lines.append(f"## 3. State-Tracking & Dynamic-NIAH Arena (`{af.name}`, preset=`{ad.get('preset')}`)\n")
        for tname, tdata in ad.get("tasks", {}).items():
            eval_ls = tdata.get("eval_lengths", [])
            lines.append(f"### Task: `{tname}` (train_L={tdata.get('train_len')})\n")
            hdr = "| Arch | Params | " + " | ".join(f"L={L}" for L in eval_ls) + " |"
            sep = "| :--- | :---: | " + " | ".join(":---:" for _ in eval_ls) + " |"
            lines.append(hdr)
            lines.append(sep)
            for arch, ainfo in tdata.get("archs", {}).items():
                accs = ainfo.get("eval_acc_pct", {})
                vals = " | ".join(f"{accs.get(str(L), accs.get(L, 0.0)):.1f}%" for L in eval_ls)
                lines.append(f"| `{arch}` | {ainfo.get('params', 0):,} | {vals} |")
            lines.append("")

    report = "\n".join(lines)
    out = runs_dir / "SUMMARY.md"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved Markdown summary to {out.resolve()}")


if __name__ == "__main__":
    main()

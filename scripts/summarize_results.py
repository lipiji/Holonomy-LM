"""Aggregate all Base & SFT JSON reports under `runs/` into a paper-ready Markdown comparison table."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    runs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "runs")
    base_rows = []
    sft_rows = []

    for p in sorted(runs_dir.rglob("base_results.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        base_rows.append((p.parent.name, d))
    for p in sorted(runs_dir.rglob("sft_results.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        sft_rows.append((p.parent.name, d))

    lines = ["# Holonomy-LM Experimental Comparison Summary\n"]

    if base_rows:
        lines.append("## 1. Base Pretraining Results\n")
        lines.append("| Run | Arch | Preset | Params | Steps | Peak VRAM (MB) | Val Wilson | OOD PPLs |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
        for name, d in base_rows:
            ppls = ", ".join(f"L={k}:{v}" for k, v in d.get("val_ppls", {}).items())
            lines.append(
                f"| `{name}` | `{d['arch']}` | `{d['preset']}` | {d['params']:,} | {d['steps']} | "
                f"{d.get('peak_vram_mb', 0):.0f} | {d.get('val_wilson_curvature', 0):.4f} | {ppls} |"
            )
        lines.append("")

    if sft_rows:
        lines.append("## 2. Supervised Fine-Tuning (SFT) Results\n")
        lines.append("| Run | Arch | Params | Dataset | Steps | Val CE Loss | Val PPL | Val Wilson |")
        lines.append("| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |")
        for name, d in sft_rows:
            lines.append(
                f"| `{name}` | `{d['arch']}` | {d['params']:,} | `{d['sft_dataset']}` | {d['steps']} | "
                f"{d['val_ce_loss']:.4f} | {d['val_ppl']:.2f} | {d.get('val_wilson_curvature', 0):.4f} |"
            )
        lines.append("")

    report = "\n".join(lines)
    out = runs_dir / "SUMMARY.md"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved Markdown summary to {out.resolve()}")


if __name__ == "__main__":
    main()

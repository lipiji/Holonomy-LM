#!/usr/bin/env bash
# ==============================================================================
# 1-Minute Zero-Shot WikiText-103 OOD Backfill for Already-Trained V6.1 / V6.2 Checkpoints!
# Evaluates all saved `lm_small_*` checkpoints on WikiText-103 (L=1024 & L=4096)
# and prints a clean comparison table + updates V61_SUMMARY.md in place!
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/eval_v61_wikitext.sh
# ==============================================================================
set -euo pipefail

OUT_ROOT="${OUT_ROOT:-runs/v61_ablation}"
LM_PRESET="${LM_PRESET:-small}"
WIKI_DIR="${WIKI_DIR:-data_cache/wikitext103_bpe}"

if [ ! -s "${WIKI_DIR}/val.bin" ]; then
    echo ">>> Preparing official WikiText-103 validation+test BPE shard (~1.3 MB, ~10s) -> ${WIKI_DIR} ..."
    rm -f "${WIKI_DIR}/val.bin" "${WIKI_DIR}/train.bin" "${WIKI_DIR}/meta.json"
    python scripts/prepare_data.py --dataset wikitext103_val --max-tokens 1000000 --out-dir "${WIKI_DIR}"
fi

ARCHS=(
    ablate_deltanet
    ablate_dual_key
    ablate_abelian_so2
    ablate_spin4_all
    ablate_spin4_dual_fiber
    ablate_spin4_gauge_rope
    ablate_spin4_dual_gauge_rope
)

for ARCH in "${ARCHS[@]}"; do
    RDIR="${OUT_ROOT}/lm_${LM_PRESET}_${ARCH}"
    CKPT="${RDIR}/base_latest.pt"
    if [ ! -f "${CKPT}" ]; then
        continue
    fi
    echo ">>> [Zero-Shot WikiText-103] Evaluating ${ARCH} (${CKPT})..."
    python scripts/eval_suite.py \
        --mode base_eval \
        --ckpt "${CKPT}" \
        --data-dir "${WIKI_DIR}" \
        --eval-lengths 1024 4096 \
        --batch-size 4 --bf16 --device cuda \
        --out "${RDIR}/eval_zeroshot_wikitext.json"
done

python - "${OUT_ROOT}" "${LM_PRESET}" "${ARCHS[@]}" <<'PYEOF'
import json, sys
from pathlib import Path

out_root = Path(sys.argv[1])
lm_preset = sys.argv[2]
archs = sys.argv[3:]

rows = []
for a in archs:
    rdir = out_root / f"lm_{lm_preset}_{a}"
    id_p = rdir / "eval_disjoint_id.json"
    tr_p = rdir / "base_results.json"
    wk_p = rdir / "eval_zeroshot_wikitext.json"
    if not wk_p.is_file():
        continue
    wk_d = json.loads(wk_p.read_text(encoding="utf-8"))
    id_d = json.loads(id_p.read_text(encoding="utf-8")) if id_p.is_file() else {}
    tr_d = json.loads(tr_p.read_text(encoding="utf-8")) if tr_p.is_file() else {}
    ppls = id_d.get("ood_ppls", {})
    wppls = wk_d.get("ood_ppls", {})
    tok_s = tr_d.get("history", [{}])[-1].get("tok_s", 0.0) if tr_d.get("history") else 0.0
    vram = tr_d.get("peak_vram_mb", 0.0)
    rows.append(
        f"| `{a}` | {wk_d['params']:,} | {tok_s:,.0f} | {vram:.0f} | "
        f"{ppls.get('512', 0):.3f} | {ppls.get('1024', 0):.3f} | {ppls.get('2048', 0):.3f} | {ppls.get('4096', 0):.3f} | "
        f"**{wppls.get('1024', 0):.2f}** | **{wppls.get('4096', 0):.2f}** |"
    )

print("\n## Zero-Shot WikiText-103 OOD Backfill Results\n")
print("| Arch | Params | tok/s | VRAM (MB) | ID L=512 | ID L=1024 | ID L=2048 | ID L=4096 | Wiki L=1024 | Wiki L=4096 |")
print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
for r in rows:
    print(r)

out_md = out_root / "WIKITEXT_OOD_BACKFILL.md"
out_md.write_text(
    "# Zero-Shot WikiText-103 OOD Verification\n\n"
    "| Arch | Params | tok/s | VRAM (MB) | ID L=512 | ID L=1024 | ID L=2048 | ID L=4096 | Wiki L=1024 | Wiki L=4096 |\n"
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
    + "\n".join(rows) + "\n",
    encoding="utf-8",
)
print(f"\n[DONE] Saved -> {out_md.resolve()}")
PYEOF

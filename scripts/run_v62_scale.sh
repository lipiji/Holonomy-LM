#!/usr/bin/env bash
# ==============================================================================
# Holonomy-LM V6.2 Multi-GPU Scaling Law Showdown (Strictly Document-Disjoint!)
#
# Clean 3-way head-to-head comparison at Base (136M) or Medium (343M) scale:
#   1. holonomy_v62     : Unified Dual-Fiber (50% Flat + 50% Spin(4) + 50/50 Dual-Fiber Gauge-RoPE)
#   2. deltanet_hybrid  : Identical decay (1.5..7.5), identical SWA(512), +/-0.5% param-matched
#   3. llama_rope       : Full-Attention RoPE Transformer, +/-0.5% param-matched
#
# Hardened Features:
#   - Strictly document-disjoint zero-overlap shards (`exact_doc_overlap == 0`) + SHA-256 audit
#   - Non-empty `[ ! -s ]` shard checks (zero empty-file mmap failures)
#   - Auto-skips already-completed architectures (safe resume after shared-GPU interruptions!)
#   - Shared-GPU safe VRAM defaults (~10-12 GB/card) + exact global token budget on 4 or 8 GPUs
#   - Evaluates ID (L=512..4096), 8x OOD (L=8192 at bs=1, zero OOM), & Zero-Shot WikiText-103!
#
# Usage:
#   # 136M Base on 600M strictly disjoint tokens (~1.5h on 8 GPUs / ~3h on 4 GPUs):
#   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PRESET=base bash scripts/run_v62_scale.sh 2>&1 | tee runs/log_v62_scale_base.txt
#
#   # 343M Medium on 1.5B strictly disjoint tokens (~6-7h on 8 GPUs):
#   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PRESET=medium bash scripts/run_v62_scale.sh 2>&1 | tee runs/log_v62_scale_medium.txt
# ==============================================================================
set -euo pipefail

export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=',' read -ra GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
else
    mapfile -t GPU_LIST < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
NUM_GPUS="${#GPU_LIST[@]}"
if [ "${NUM_GPUS}" -lt 1 ]; then
    echo "ERROR: No GPUs detected."
    exit 1
fi

MASTER_PORT="${MASTER_PORT:-29533}"
PRESET="${PRESET:-base}"

if [ "${PRESET}" = "medium" ]; then
    MAX_TOKENS="${MAX_TOKENS:-1500000000}"
    DATA_DIR="${DATA_DIR:-data_cache/general_code_mix_disjoint_1500m_bpe}"
    BASE_STEPS="${BASE_STEPS:-11000}"   # 11000 * 131072 = 1.44B tokens (~1 clean epoch)
    GLOBAL_TOK="${GLOBAL_TOK:-131072}"
    LR="${LR:-3e-4}"
    MICRO_BS="${MICRO_BS:-4}"           # ~10-12 GB/card with grad-ckpt (shared-GPU safe!)
    GRAD_CKPT="${GRAD_CKPT:-1}"
else
    MAX_TOKENS="${MAX_TOKENS:-600000000}"
    DATA_DIR="${DATA_DIR:-data_cache/general_code_mix_disjoint_600m_bpe}"
    BASE_STEPS="${BASE_STEPS:-9000}"    # 9000 * 65536 = 590M tokens (~1 clean epoch)
    GLOBAL_TOK="${GLOBAL_TOK:-65536}"
    LR="${LR:-4e-4}"
    MICRO_BS="${MICRO_BS:-4}"           # ~11-12 GB/card without grad-ckpt (fast + shared-GPU safe!)
    GRAD_CKPT="${GRAD_CKPT:-0}"
fi

ACCUM="${ACCUM:-$(( (GLOBAL_TOK + NUM_GPUS * MICRO_BS * 1024 - 1) / (NUM_GPUS * MICRO_BS * 1024) ))}"
if [ "${ACCUM}" -lt 1 ]; then ACCUM=1; fi

WIKI_DIR="${WIKI_DIR:-data_cache/wikitext103_bpe}"
OUT_ROOT="${OUT_ROOT:-runs/v62_scale_${PRESET}}"
if [ -n "${ARCHS_OVERRIDE:-}" ]; then
    read -ra ARCHS <<< "${ARCHS_OVERRIDE}"
else
    ARCHS=(holonomy_v62 deltanet_hybrid llama_rope)
fi

mkdir -p "${OUT_ROOT}"

echo "========================================================================"
echo "Holonomy-LM V6.2 Scaling Law Showdown (Zero-Overlap Disjoint)"
echo "  PRESET=${PRESET} | GPUs=${NUM_GPUS} (${GPU_LIST[*]}) | ARCHS=${ARCHS[*]}"
echo "  DATA=${DATA_DIR} (${MAX_TOKENS} tokens) | STEPS=${BASE_STEPS}"
echo "  BATCH=${MICRO_BS}/gpu x accum=${ACCUM} x ${NUM_GPUS} GPUs = $((MICRO_BS * ACCUM * NUM_GPUS * 1024)) tok/step | ckpt=${GRAD_CKPT}"
echo "========================================================================"

if [ ! -s "${DATA_DIR}/train.bin" ] || [ ! -s "${DATA_DIR}/val.bin" ] || [ ! -s "${DATA_DIR}/meta.json" ]; then
    rm -f "${DATA_DIR}/train.bin" "${DATA_DIR}/val.bin" "${DATA_DIR}/meta.json"
    python scripts/prepare_data.py --dataset general_code_mix --max-tokens "${MAX_TOKENS}" --out-dir "${DATA_DIR}"
fi
python -c "
import json
from pathlib import Path
from data.pretrain_data import verify_disjoint_shards
rep = verify_disjoint_shards('${DATA_DIR}')
print('[DATA AUDIT]', json.dumps(rep, indent=2))
assert rep['exact_doc_overlap'] == 0, f'Overlap detected: {rep}'
Path('${OUT_ROOT}/data_audit.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
"

if [ ! -s "${WIKI_DIR}/val.bin" ]; then
    rm -f "${WIKI_DIR}/val.bin" "${WIKI_DIR}/train.bin" "${WIKI_DIR}/meta.json"
    python scripts/prepare_data.py --dataset wikitext103_val --max-tokens 1000000 --out-dir "${WIKI_DIR}"
fi

CKPT_FLAG=()
if [ "${GRAD_CKPT}" = "1" ]; then
    CKPT_FLAG=(--grad-checkpoint)
fi

for ARCH in "${ARCHS[@]}"; do
    RDIR="${OUT_ROOT}/base_${PRESET}_${ARCH}"
    if [ -s "${RDIR}/eval_disjoint_id.json" ] && [ -s "${RDIR}/eval_ood_8192.json" ] && [ -s "${RDIR}/eval_zeroshot_wikitext.json" ]; then
        echo ">>> [Skip] ${ARCH} (${PRESET}) already trained & evaluated in ${RDIR}."
        continue
    fi
    mkdir -p "${RDIR}"

    if [ ! -s "${RDIR}/base_results.json" ]; then
        echo "------------------------------------------------------------------------"
        echo ">>> [V6.2 Scale] ${ARCH} (${PRESET}, ${NUM_GPUS} GPUs, steps=${BASE_STEPS})"
        echo "------------------------------------------------------------------------"
        if [ "${NUM_GPUS}" -gt 1 ]; then
            torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}" scripts/train_base.py \
                --arch "${ARCH}" --preset "${PRESET}" --data-dir "${DATA_DIR}" \
                --seq-len 1024 --eval-lengths 512 1024 2048 4096 \
                --batch-size "${MICRO_BS}" --grad-accum "${ACCUM}" \
                --steps "${BASE_STEPS}" --eval-every $(( BASE_STEPS / 3 )) \
                --lr "${LR}" --wilson-weight 0.0 --ponder-weight 0.0 \
                --bf16 "${CKPT_FLAG[@]}" --out-dir "${RDIR}"
        else
            python scripts/train_base.py \
                --arch "${ARCH}" --preset "${PRESET}" --data-dir "${DATA_DIR}" \
                --seq-len 1024 --eval-lengths 512 1024 2048 4096 \
                --batch-size "${MICRO_BS}" --grad-accum "${ACCUM}" \
                --steps "${BASE_STEPS}" --eval-every $(( BASE_STEPS / 3 )) \
                --lr "${LR}" --wilson-weight 0.0 --ponder-weight 0.0 \
                --bf16 "${CKPT_FLAG[@]}" --out-dir "${RDIR}"
        fi
    fi

    CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/eval_suite.py \
        --mode base_eval --ckpt "${RDIR}/base_latest.pt" --data-dir "${DATA_DIR}" \
        --eval-lengths 512 1024 2048 4096 --batch-size 4 --bf16 --device cuda \
        --out "${RDIR}/eval_disjoint_id.json"

    # Dedicated bs=1 8x OOD extrapolation check (safe even for quadratic full-attention llama_rope!)
    CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/eval_suite.py \
        --mode base_eval --ckpt "${RDIR}/base_latest.pt" --data-dir "${DATA_DIR}" \
        --eval-lengths 8192 --batch-size 1 --bf16 --device cuda \
        --out "${RDIR}/eval_ood_8192.json"

    CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/eval_suite.py \
        --mode base_eval --ckpt "${RDIR}/base_latest.pt" --data-dir "${WIKI_DIR}" \
        --eval-lengths 1024 4096 --batch-size 2 --bf16 --device cuda \
        --out "${RDIR}/eval_zeroshot_wikitext.json"
done

python - "${OUT_ROOT}" "${PRESET}" "${ARCHS[@]}" <<'PYEOF'
import json, sys
from pathlib import Path

out_root, preset = Path(sys.argv[1]), sys.argv[2]
archs = sys.argv[3:]
audit_p = out_root / "data_audit.json"
lines = [
    f"# Holonomy-LM V6.2 Scaling Law Showdown (`{preset}`, Strictly Document-Disjoint)",
    "",
]
if audit_p.is_file():
    ad = json.loads(audit_p.read_text(encoding="utf-8"))
    lines.append(
        f"- **Data Audit**: `exact_doc_overlap = {ad['exact_doc_overlap']}` | "
        f"`train_docs = {ad['train_docs_checked']}` | `val_docs = {ad['val_docs_checked']}` | "
        f"`train_sha256 = {ad['train_sha256'][:16]}...`"
    )
    lines.append("")

lines.extend([
    "| Arch | Params | tok/s | VRAM (MB) | ID L=512 | ID L=1024 | ID L=2048 | ID L=4096 | OOD L=8192 | Wiki L=1024 | Wiki L=4096 |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
])
for a in archs:
    rdir = out_root / f"base_{preset}_{a}"
    id_p = rdir / "eval_disjoint_id.json"
    tr_p = rdir / "base_results.json"
    wk_p = rdir / "eval_zeroshot_wikitext.json"
    e8_p = rdir / "eval_ood_8192.json"
    if not id_p.is_file():
        continue
    id_d = json.loads(id_p.read_text(encoding="utf-8"))
    tr_d = json.loads(tr_p.read_text(encoding="utf-8")) if tr_p.is_file() else {}
    wk_d = json.loads(wk_p.read_text(encoding="utf-8")) if wk_p.is_file() else {}
    e8_d = json.loads(e8_p.read_text(encoding="utf-8")) if e8_p.is_file() else {}
    ppls = id_d.get("ood_ppls", {})
    wppls = wk_d.get("ood_ppls", {})
    p8 = e8_d.get("ood_ppls", {}).get("8192", 0.0)
    tok_s = tr_d.get("history", [{}])[-1].get("tok_s", 0.0) if tr_d.get("history") else 0.0
    lines.append(
        f"| `{a}` | {id_d['params']:,} | {tok_s:,.0f} | {tr_d.get('peak_vram_mb', 0):.0f} | "
        f"{ppls.get('512', 0):.3f} | {ppls.get('1024', 0):.3f} | {ppls.get('2048', 0):.3f} | {ppls.get('4096', 0):.3f} | "
        f"{p8:.3f} | {wppls.get('1024', 0):.2f} | {wppls.get('4096', 0):.2f} |"
    )
md = out_root / "V62_SCALE_SUMMARY.md"
md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
PYEOF

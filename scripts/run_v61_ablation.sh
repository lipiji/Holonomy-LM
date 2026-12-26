#!/usr/bin/env bash
# ==============================================================================
# Holonomy-LM V6.1 Single-Factor Scientific Discrimination Suite
# (Directly answers Reviewer Sections 3.3, 5.2, 8.1, 8.3 & 10.2!)
#
# Holds EVERY confounding variable 100% CONSTANT across all 6 models:
#   - Identical K=1 depth (NO recurrent Core, NO Wilson loss, NO heuristic gadgets)
#   - Identical multi-scale decay spectrum (alpha_bias: 1.5 -> 7.5 across ALL mixers!)
#   - Identical SWA (window=512 every 4 layers) & tight +-1% parameter parity
#
# The 6 Single-Factor Architectures:
#   1. ablate_deltanet         : Shared erase/write key (a_t = b_t), R_t = I
#   2. ablate_dual_key         : Reviewer 3.3 null hypothesis: decoupled (a_t, b_t), R_t = I
#   3. ablate_abelian_so2      : Exact commuting 2D SO(2)^8 rotations (R_t R_s = R_s R_t)
#   4. ablate_spin4_all        : Non-Abelian Spin(4)^4 on ALL heads (no static heads)
#   5. ablate_spin4_dual_fiber : 50% hard static (R_t = I) + 50% non-Abelian Spin(4)^4
#   6. ablate_spin4_gauge_rope : Identical to #5 + FIXED inverse-frame Gauge-RoPE on SWA!
#
# Usage (runs comfortably on 1 or 2 shared 3090 GPUs in ~35-50 min total!):
#   CUDA_VISIBLE_DEVICES=2,3 bash scripts/run_v61_ablation.sh
#   # Or single GPU:
#   CUDA_VISIBLE_DEVICES=2 bash scripts/run_v61_ablation.sh
# ==============================================================================
set -euo pipefail

export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=',' read -ra _GPU_ARR <<< "${CUDA_VISIBLE_DEVICES}"
    NUM_GPUS="${#_GPU_ARR[@]}"
else
    NUM_GPUS="$(nvidia-smi -L | wc -l)"
fi

MASTER_PORT="${MASTER_PORT:-29511}"
ARENA_STEPS="${ARENA_STEPS:-1500}"
ARENA_BS="${ARENA_BS:-32}"
LM_STEPS="${LM_STEPS:-2000}"
LM_TOKENS="${LM_TOKENS:-100000000}"
LM_PRESET="${LM_PRESET:-small}"
LM_DATA_DIR="${LM_DATA_DIR:-data_cache/general_code_mix_disjoint_100m_bpe}"
WIKI_DIR="${WIKI_DIR:-data_cache/wikitext103_bpe}"
OUT_ROOT="${OUT_ROOT:-runs/v61_ablation}"

ARCHS=(
    ablate_deltanet
    ablate_dual_key
    ablate_abelian_so2
    ablate_spin4_all
    ablate_spin4_dual_fiber
    ablate_spin4_gauge_rope
)

mkdir -p "${OUT_ROOT}"

echo "========================================================================"
echo ">>> [Stage 0] Running V6.1 Strict P0 Verification & Triton Kernel Tests"
echo "========================================================================"
python tests/test_full_suite.py
python tests/test_curvature_ttt.py
python tests/test_meta_ttt.py
python tests/test_triton_kernel.py

echo "========================================================================"
echo ">>> [Stage 1] 6-Way Single-Factor Discrimination Arena (incl. Gold-Free var_exec_blind)"
echo "========================================================================"
python scripts/run_state_arena.py \
    --task all \
    --archs "${ARCHS[@]}" \
    --preset tiny \
    --steps "${ARENA_STEPS}" \
    --batch-size "${ARENA_BS}" \
    --wilson-weight 0.0 --ponder-weight 0.0 \
    --bf16 --device cuda \
    --out "${OUT_ROOT}/arena_6way_single_factor.json"

echo "========================================================================"
echo ">>> [Stage 2] Strictly Document-Disjoint Zero-Overlap LM + Zero-Shot WikiText-103"
echo "========================================================================"
if [ ! -f "${LM_DATA_DIR}/meta.json" ]; then
    python scripts/prepare_data.py \
        --dataset general_code_mix \
        --max-tokens "${LM_TOKENS}" \
        --out-dir "${LM_DATA_DIR}"
fi

# Prove exact 0 whole-document train/val overlap & record SHA-256 manifest!
python -c "
import json
from pathlib import Path
from data.pretrain_data import verify_disjoint_shards
rep = verify_disjoint_shards('${LM_DATA_DIR}')
print('[DATA AUDIT]', json.dumps(rep, indent=2))
assert rep['exact_doc_overlap'] == 0, f'Overlap detected: {rep}'
Path('${OUT_ROOT}/data_audit.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
"

LM_BS="${LM_BS:-4}"
LM_ACCUM="$(( (65536 + NUM_GPUS * LM_BS * 1024 - 1) / (NUM_GPUS * LM_BS * 1024) ))"
if [ "${LM_ACCUM}" -lt 1 ]; then LM_ACCUM=1; fi

for ARCH in "${ARCHS[@]}"; do
    RUN_DIR="${OUT_ROOT}/lm_${LM_PRESET}_${ARCH}"
    echo "------------------------------------------------------------------------"
    echo ">>> [Disjoint LM] ${ARCH} (${LM_PRESET}, ${NUM_GPUS} GPUs, bs=${LM_BS}x${LM_ACCUM}, steps=${LM_STEPS})"
    echo "------------------------------------------------------------------------"
    if [ "${NUM_GPUS}" -gt 1 ]; then
        torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}" scripts/train_base.py \
            --arch "${ARCH}" --preset "${LM_PRESET}" --data-dir "${LM_DATA_DIR}" \
            --seq-len 1024 --eval-lengths 512 1024 2048 4096 \
            --batch-size "${LM_BS}" --grad-accum "${LM_ACCUM}" \
            --steps "${LM_STEPS}" --eval-every 1000 --lr 4e-4 --wilson-weight 0.0 --ponder-weight 0.0 \
            --bf16 --grad-checkpoint --out-dir "${RUN_DIR}"
    else
        python scripts/train_base.py \
            --arch "${ARCH}" --preset "${LM_PRESET}" --data-dir "${LM_DATA_DIR}" \
            --seq-len 1024 --eval-lengths 512 1024 2048 4096 \
            --batch-size "${LM_BS}" --grad-accum "${LM_ACCUM}" \
            --steps "${LM_STEPS}" --eval-every 1000 --lr 4e-4 --wilson-weight 0.0 --ponder-weight 0.0 \
            --bf16 --grad-checkpoint --out-dir "${RUN_DIR}"
    fi

    python scripts/eval_suite.py \
        --mode base_eval \
        --ckpt "${RUN_DIR}/base_latest.pt" \
        --data-dir "${LM_DATA_DIR}" \
        --eval-lengths 512 1024 2048 4096 \
        --batch-size 1 --bf16 --device cuda \
        --out "${RUN_DIR}/eval_disjoint_id.json"

    if [ -f "${WIKI_DIR}/val.bin" ]; then
        python scripts/eval_suite.py \
            --mode base_eval \
            --ckpt "${RUN_DIR}/base_latest.pt" \
            --data-dir "${WIKI_DIR}" \
            --eval-lengths 1024 4096 \
            --batch-size 1 --bf16 --device cuda \
            --out "${RUN_DIR}/eval_zeroshot_wikitext.json"
    fi
done

echo "========================================================================"
echo "ALL V6.1 SINGLE-FACTOR DISCRIMINATION EXPERIMENTS COMPLETE! See ${OUT_ROOT}/"
echo "========================================================================"

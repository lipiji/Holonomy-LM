#!/usr/bin/env bash
# ==============================================================================
# Holonomy-LM V7-Continuous Golden A / B / C Verification Suite
#
# V7-Continuous comparisons (all three use the same FFN width):
#   - Arch A (`v7_open_a`)      : Width-matched open-loop baseline (gamma == 0)
#   - Arch B (`v7_framefree_b`) : Param-matched frame-free negative control z_t = u^T p
#   - Arch C (`v7_closed_c`)    : True closed-loop z_t = u^T C_{t-1} p (gamma_0 = 0.05)
#   - Arch C0 (`v7_closed_c_g0`): Init ablation with exact gamma_0 = 0.0 (Stage 1)
#
# Stages (only completed jobs with matching arguments, code and data are reused):
#   Stage 0   : V7 unit tests + full regression suite + Triton V7 GPU exactness & bench (~30s)
#   Stage 0.5 : Optional 3-min large-sample (up to 64/128 batches) 136M backfill if ckpts exist
#   Stage 1   : 5M 4-Task V7 Mechanism Arena (parallel across GPUs, ~15-20 min):
#                 cond_a5 (+ 4-way SO(4) Counter-Condition Swap!)
#                 dyn_alias_quad (+ 4-way Counterfactual Quadruplet EM!)
#                 mqar_overwrite (flat memory preservation)
#                 var_exec_blind_short (All-4 EM & Order-Swap EM)
#   Stage 2   : 57M Strictly Disjoint Zero-Overlap Real LM A / B / C (~45 min on 4 GPUs)
#                 + Large-sample ID (64 batches) & WikiText-103 OOD (up to 128 batches)
#                 + Emergent Geometric Compatibility (||A^T u||_2 / ||A||_2) telemetry!
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_v7_abc.sh 2>&1 | tee runs/log_v7_abc.txt
#
#   # Mechanism Arena ONLY (~15-20 min, skip 57M LM):
#   RUN_STAGE2=0 CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_v7_abc.sh 2>&1 | tee runs/log_v7_abc.txt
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

MASTER_PORT="${MASTER_PORT:-29544}"
OUT_ROOT="${OUT_ROOT:-runs/v7_abc}"
RUN_STAGE0="${RUN_STAGE0:-1}"
RUN_136M_BACKFILL="${RUN_136M_BACKFILL:-1}"
RUN_STAGE1="${RUN_STAGE1:-1}"
RUN_STAGE2="${RUN_STAGE2:-1}"

ARENA_STEPS="${ARENA_STEPS:-2000}"
ARENA_BS="${ARENA_BS:-64}"
ARENA_PRESET="${ARENA_PRESET:-tiny}"
ARENA_SEED="${ARENA_SEED:-42}"

LM_PRESET="${LM_PRESET:-small}"
LM_STEPS="${LM_STEPS:-2200}"
LM_SEED="${LM_SEED:-42}"
LM_DATA_DIR="${LM_DATA_DIR:-data_cache/general_code_mix_disjoint_150m_bpe}"
WIKI_DIR="${WIKI_DIR:-data_cache/wikitext103_bpe}"
GLOBAL_TOK="${GLOBAL_TOK:-65536}"
LM_BS="${LM_BS:-8}"        # ~10-12 GB/card on 24GB GPUs (shared-GPU safe + fast launch ratio!)
LM_ACCUM="${LM_ACCUM:-$(( (GLOBAL_TOK + NUM_GPUS * LM_BS * 1024 - 1) / (NUM_GPUS * LM_BS * 1024) ))}"
if [ "${LM_ACCUM}" -lt 1 ]; then LM_ACCUM=1; fi
GRAD_CKPT="${GRAD_CKPT:-0}"

mkdir -p "${OUT_ROOT}/arena_parts"

echo "========================================================================"
echo "Holonomy-LM V7-Continuous Golden A / B / C Verification Suite"
echo "  GPUs (${NUM_GPUS})  : ${GPU_LIST[*]}"
echo "  OUT_ROOT  : ${OUT_ROOT}"
echo "  Stage 1   : Arena (${ARENA_PRESET}, steps=${ARENA_STEPS}, bs=${ARENA_BS})"
echo "  Stage 2   : Disjoint LM (${LM_PRESET}, bs=${LM_BS}/gpu x accum=${LM_ACCUM} x ${NUM_GPUS} GPUs = $((LM_BS * LM_ACCUM * NUM_GPUS * 1024)) tok/step, steps=${LM_STEPS})"
echo "========================================================================"

# ------------------------------------------------------------------------------
# Stage 0: Unit Tests & Triton V7 Closed-Loop GPU Verification
# ------------------------------------------------------------------------------
if [ "${RUN_STAGE0}" = "1" ]; then
    echo ">>> [Stage 0] Running V7 Closed-Loop Tests, Full Suite, & Triton GPU Benchmark..."
    if python -c 'import pytest' 2>/dev/null; then
        CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python -m pytest -q tests/test_v7_*.py
    else
        echo "[Info] Install pytest to include the V7 regression tests."
        CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python tests/test_v7_closed_loop.py
    fi
    CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python tests/test_full_suite.py
    CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python tests/test_triton_kernel.py
fi

# ------------------------------------------------------------------------------
# Stage 0.5: Optional 3-Minute Large-Sample 136M Backfill (Eliminates eval_batches=8 noise!)
# ------------------------------------------------------------------------------
BASE136_ROOT="runs/v62_scale_base"
BASE136_DATA="data_cache/general_code_mix_disjoint_600m_bpe"
if [ "${RUN_STAGE2}" = "1" ] || { [ "${RUN_136M_BACKFILL}" = "1" ] && [ -s "${BASE136_ROOT}/base_base_holonomy_v62/base_latest.pt" ] && [ -s "${WIKI_DIR}/val.bin" ]; }; then
    WIKI_DIR=$(python scripts/v7_suite.py prepare "${WIKI_DIR}" wikitext103_val 1000000)
fi
BACKFILL_ARCHS=()
BACKFILL_ID=0
if [ "${RUN_136M_BACKFILL}" = "1" ] && [ -s "${BASE136_ROOT}/base_base_holonomy_v62/base_latest.pt" ] && [ -s "${WIKI_DIR}/val.bin" ]; then
    echo "========================================================================"
    echo ">>> [Stage 0.5] 136M Large-Sample Backfill (up to 64 ID and 128 Wiki batches)"
    echo "========================================================================"
    mkdir -p "${OUT_ROOT}/base136_full_eval"
    for A136 in holonomy_v62 deltanet_hybrid llama_rope; do
        CK="${BASE136_ROOT}/base_base_${A136}/base_latest.pt"
        [ -s "${CK}" ] || continue
        BACKFILL_ARCHS+=("${A136}")
        ID_OUT="${OUT_ROOT}/base136_full_eval/id64_${A136}.json"
        WK_OUT="${OUT_ROOT}/base136_full_eval/wiki128_${A136}.json"
        if [ -s "${BASE136_DATA}/val.bin" ]; then
            BACKFILL_ID=1
            echo "  [136M ID-64] ${A136}..."
            CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/v7_suite.py run python scripts/eval_suite.py \
                --mode base_eval --ckpt "${CK}" --data-dir "${BASE136_DATA}" \
                --eval-lengths 512 1024 2048 4096 --batch-size 4 --eval-batches 64 --bf16 --device cuda \
                --out "${ID_OUT}"
        fi
        echo "  [136M Wiki-128] ${A136}..."
        CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/v7_suite.py run python scripts/eval_suite.py \
            --mode base_eval --ckpt "${CK}" --data-dir "${WIKI_DIR}" \
            --eval-lengths 1024 4096 --batch-size 2 --eval-batches 128 --bf16 --device cuda \
            --out "${WK_OUT}"
    done
fi

# ------------------------------------------------------------------------------
# Stage 1: 5M 4-Task V7 Mechanism Arena (Parallel Wave Execution across GPUs)
# ------------------------------------------------------------------------------
if [ "${RUN_STAGE1}" = "1" ]; then
    echo "========================================================================"
    echo ">>> [Stage 1] 5M 4-Task V7 Mechanism Arena (A / B / C / C0)"
    echo "========================================================================"
    ARENA_ARCHS=(v7_open_a v7_framefree_b v7_closed_c v7_closed_c_g0)
    ARENA_TASKS=(cond_a5 dyn_alias_quad mqar_overwrite var_exec_blind_short)

    pids=()
    tags=()
    flush_wave() {
        if [ "${#pids[@]}" -eq 0 ]; then return; fi
        local failed=0
        echo "  [Wait] Running wave in parallel: ${tags[*]} ..."
        for idx in "${!pids[@]}"; do
            if wait "${pids[$idx]}"; then
                echo "      [Done] ${tags[$idx]}"
            else
                echo "      [Failed] ${tags[$idx]}" >&2
                failed=1
            fi
        done
        pids=()
        tags=()
        return "${failed}"
    }

    slot=0
    for TASK in "${ARENA_TASKS[@]}"; do
        for ARCH in "${ARENA_ARCHS[@]}"; do
            TAG="${ARCH}__${TASK}"
            JSON_F="${OUT_ROOT}/arena_parts/${TAG}.json"
            LOG_F="${OUT_ROOT}/arena_parts/log_${TAG}.txt"
            GPU_ID="${GPU_LIST[$slot]}"
            echo "  [Launch] GPU ${GPU_ID} -> ${ARCH} on ${TASK}"
            CUDA_VISIBLE_DEVICES="${GPU_ID}" python scripts/v7_suite.py run python scripts/run_state_arena.py \
                --task "${TASK}" \
                --archs "${ARCH}" \
                --preset "${ARENA_PRESET}" \
                --steps "${ARENA_STEPS}" \
                --batch-size "${ARENA_BS}" \
                --seed "${ARENA_SEED}" \
                --wilson-weight 0.0 --ponder-weight 0.0 \
                --bf16 --device cuda \
                --out "${JSON_F}" >> "${LOG_F}" 2>&1 &
            pids+=("$!")
            tags+=("${TAG}")
            slot=$(( slot + 1 ))
            if [ "${slot}" -ge "${NUM_GPUS}" ]; then
                flush_wave
                slot=0
            fi
        done
    done
    flush_wave
fi

# ------------------------------------------------------------------------------
# Stage 2: 57M Strictly Disjoint Zero-Overlap Real LM Golden A / B / C
# ------------------------------------------------------------------------------
if [ "${RUN_STAGE2}" = "1" ]; then
    echo "========================================================================"
    echo ">>> [Stage 2] 57M Strictly Disjoint Real LM Golden A / B / C"
    echo "========================================================================"
    LM_DATA_DIR=$(python scripts/v7_suite.py prepare "${LM_DATA_DIR}" general_code_mix 150000000)
    TRAIN=(python)
    if [ "${NUM_GPUS}" -gt 1 ]; then
        TRAIN=(torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}")
    fi
    CKPT_FLAG=()
    if [ "${GRAD_CKPT}" = "1" ]; then
        CKPT_FLAG=(--grad-checkpoint)
    fi
    EVAL_EVERY=$(( LM_STEPS > 1 ? LM_STEPS / 2 : 1 ))
    for ARCH in v7_open_a v7_framefree_b v7_closed_c; do
        RDIR="${OUT_ROOT}/lm_${LM_PRESET}_${ARCH}"
        python scripts/v7_suite.py run "${TRAIN[@]}" scripts/train_base.py \
            --arch "${ARCH}" --preset "${LM_PRESET}" --data-dir "${LM_DATA_DIR}" \
            --seq-len 1024 --eval-lengths 512 1024 2048 4096 \
            --batch-size "${LM_BS}" --grad-accum "${LM_ACCUM}" --seed "${LM_SEED}" \
            --steps "${LM_STEPS}" --eval-every "${EVAL_EVERY}" \
            --lr 6e-4 --wilson-weight 0.0 --ponder-weight 0.0 \
            --bf16 "${CKPT_FLAG[@]}" --out-dir "${RDIR}"

        CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/v7_suite.py run python scripts/eval_suite.py \
            --mode base_eval --ckpt "${RDIR}/base_latest.pt" --data-dir "${LM_DATA_DIR}" \
            --eval-lengths 512 1024 2048 4096 --batch-size 4 --eval-batches 64 --bf16 --device cuda \
            --out "${RDIR}/eval_disjoint_id64.json"

        CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/v7_suite.py run python scripts/eval_suite.py \
            --mode base_eval --ckpt "${RDIR}/base_latest.pt" --data-dir "${WIKI_DIR}" \
            --eval-lengths 1024 4096 --batch-size 2 --eval-batches 128 --bf16 --device cuda \
            --out "${RDIR}/eval_zeroshot_wiki128.json"
    done
fi

# ------------------------------------------------------------------------------
# Stage 3: Auto-Generate Unified Markdown Scientific Report
# ------------------------------------------------------------------------------
python scripts/v7_report.py "${OUT_ROOT}" "${LM_PRESET}" \
    --arena "${RUN_STAGE1}" --lm "${RUN_STAGE2}" --backfill-id "${BACKFILL_ID}" --backfill "${BACKFILL_ARCHS[@]}"

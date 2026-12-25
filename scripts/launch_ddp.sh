#!/usr/bin/env bash
# ==============================================================================
# Holonomy-LM Arbitrary N-GPU DDP (All-Reduce) Real-Data Base + SFT + Eval Launcher
#
# Automatically detects N from CUDA_VISIBLE_DEVICES (e.g. 1, 2, 4, 8 GPUs) and
# scales gradient accumulation to keep global batch size consistent so adding
# more GPUs directly speeds up wall-clock training time!
#
# Examples:
#   # 2 GPUs (cards 0,1), straight into real-data Base + SFT:
#   CUDA_VISIBLE_DEVICES=0,1 PRESET=small BASE_STEPS=3000 bash scripts/launch_ddp.sh
#
#   # 4 GPUs (cards 0,1,2,3), 2x faster wall-clock speed automatically:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 PRESET=base BASE_STEPS=6000 bash scripts/launch_ddp.sh
#
#   # Optional: also run VRAM scaling profile / synthetic state arena:
#   CUDA_VISIBLE_DEVICES=0,1 RUN_SCALING=1 RUN_ARENA=1 bash scripts/launch_ddp.sh
# ==============================================================================
set -euo pipefail

export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# 1. Auto-detect N GPUs from CUDA_VISIBLE_DEVICES (or nvidia-smi if unset)
if [ -n "${N_GPUS:-}" ]; then
    NUM_GPUS="${N_GPUS}"
elif [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=',' read -ra _GPU_ARR <<< "${CUDA_VISIBLE_DEVICES}"
    NUM_GPUS="${#_GPU_ARR[@]}"
else
    NUM_GPUS="$(nvidia-smi -L | wc -l)"
fi

if [ "${NUM_GPUS}" -lt 1 ]; then
    echo "ERROR: Detected NUM_GPUS=${NUM_GPUS}. Set CUDA_VISIBLE_DEVICES properly."
    exit 1
fi

MASTER_PORT="${MASTER_PORT:-29500}"
PRESET="${PRESET:-small}"                             # small (~57M) | base (~135M) | medium (~350M)
PRETRAIN_DATASET="${PRETRAIN_DATASET:-general_code_mix}"
# Auto-scale default tokens, LR & SFT size for PRESET=base (135M) and PRESET=medium (350M V5 Scale-Up!)
if [ "${PRESET}" = "medium" ]; then
    MAX_TOKENS="${MAX_TOKENS:-2000000000}"            # 2.0B BPE tokens (~4.0 GB uint16) for 350M V5 Scale-Up!
    BASE_STEPS="${BASE_STEPS:-20000}"                 # 20000 * 65536 = 1.31B tokens (override BASE_STEPS=30000 for 2B!)
    BASE_LR="${BASE_LR:-3e-4}"
    SFT_MAX_SAMPLES="${SFT_MAX_SAMPLES:-48000}"       # Full sft_mix!
    DEFAULT_DATA_TAG="${PRETRAIN_DATASET}_2b_bpe"
elif [ "${PRESET}" = "base" ]; then
    MAX_TOKENS="${MAX_TOKENS:-600000000}"             # 600M BPE tokens (~1.2 GB uint16) for 135M model!
    BASE_STEPS="${BASE_STEPS:-9000}"                  # 9000 * 65536 = 590M tokens (~1 full epoch!)
    BASE_LR="${BASE_LR:-4e-4}"
    SFT_MAX_SAMPLES="${SFT_MAX_SAMPLES:-48000}"       # Full sft_mix!
    DEFAULT_DATA_TAG="${PRETRAIN_DATASET}_600m_bpe"
else
    MAX_TOKENS="${MAX_TOKENS:-150000000}"
    BASE_STEPS="${BASE_STEPS:-3000}"
    BASE_LR="${BASE_LR:-4e-4}"
    SFT_MAX_SAMPLES="${SFT_MAX_SAMPLES:-24000}"
    DEFAULT_DATA_TAG="${PRETRAIN_DATASET}_bpe"
fi
SEQ_LEN="${SEQ_LEN:-1024}"
SFT_MAX_LEN="${SFT_MAX_LEN:-1024}"
SFT_DATASET="${SFT_DATASET:-sft_mix}"
AUTO_TUNE="${AUTO_TUNE:-1}"                           # 1 = probe real free VRAM on shared GPUs & auto-select safe BS/ACCUM!
RESERVE_MB="${RESERVE_MB:-2500}"                      # Polite VRAM headroom left free for co-resident users on shared GPUs
TARGET_GLOBAL_TOKENS="${TARGET_GLOBAL_TOKENS:-65536}" # Constant effective tokens/step across any N GPUs!
SFT_TARGET_BS="${SFT_TARGET_BS:-32}"

# Optional VRAM scaling profile (off by default); Diverse Real-Case Showcase & State Arena run AFTER Base+SFT!
RUN_SCALING="${RUN_SCALING:-0}"
RUN_SHOWCASE="${RUN_SHOWCASE:-1}"
RUN_META_TTT="${RUN_META_TTT:-1}"
META_TTT_STEPS="${META_TTT_STEPS:-300}"
RUN_TTT="${RUN_TTT:-1}"
RUN_ARENA="${RUN_ARENA:-1}"
ARENA_PRESET="${ARENA_PRESET:-tiny}"
ARENA_STEPS="${ARENA_STEPS:-1500}"

HF_TOKENIZER="${HF_TOKENIZER:-}"
DATA_DIR="${DATA_DIR:-data_cache/${DEFAULT_DATA_TAG}}"

# Allow overriding architectures, e.g. ARCHS_STR="holonomy_full deltanet_hybrid llama_rope"
if [ -n "${ARCHS_STR:-}" ]; then
    read -ra ARCHS <<< "${ARCHS_STR}"
elif [ "${PRESET}" = "base" ] || [ "${PRESET}" = "medium" ]; then
    # 135M / 350M Championship 3-Way Showdown (focuses multi-GPU compute on the top 3 contenders!)
    ARCHS=(holonomy_full deltanet_hybrid llama_rope)
else
    # Full 5-way parameter-matched showdown at small scale
    ARCHS=(holonomy_full holonomy_pure deltanet_hybrid mamba_hybrid llama_rope)
fi

mkdir -p runs

echo ">>> [Stage 0] Running V5 unit tests, Curvature-TTT, Meta-TTT & Quaternion-Direct Triton self-check..."
python tests/test_full_suite.py
python tests/test_curvature_ttt.py
python tests/test_meta_ttt.py
python tests/test_triton_kernel.py

echo ">>> [Stage 1] Checking real BPE pretraining shards: ${DATA_DIR}..."
if [ ! -f "${DATA_DIR}/meta.json" ]; then
    HF_TOK_ARGS=()
    if [ -n "${HF_TOKENIZER}" ]; then
        HF_TOK_ARGS=(--hf-tokenizer "${HF_TOKENIZER}")
    fi
    python scripts/prepare_data.py \
        --dataset "${PRETRAIN_DATASET}" \
        --max-tokens "${MAX_TOKENS}" \
        "${HF_TOK_ARGS[@]}" \
        --out-dir "${DATA_DIR}"
else
    echo "    Found existing ${DATA_DIR}/meta.json — skipping download."
fi

# 2. Real-time Shared-GPU VRAM Probing & Hyperparameter Auto-Tuning
VOCAB_SIZE="$(python -c "import json; print(json.load(open('${DATA_DIR}/meta.json'))['vocab_size'])")"
if [ "${AUTO_TUNE}" = "1" ]; then
    echo ">>> [Stage 1.5] Probing real-time free VRAM across ${NUM_GPUS} shared GPU(s) (arch=${ARCHS[0]})..."
    _AUTOTUNE_EXPORTS="$(python scripts/auto_tune_gpu.py \
        --arch "${ARCHS[0]}" \
        --preset "${PRESET}" \
        --vocab-size "${VOCAB_SIZE}" \
        --seq-len "${SEQ_LEN}" \
        --sft-max-len "${SFT_MAX_LEN}" \
        --target-global-tokens "${TARGET_GLOBAL_TOKENS}" \
        --sft-target-bs "${SFT_TARGET_BS}" \
        --reserve-mb "${RESERVE_MB}" \
        --bf16)"
    eval "${_AUTOTUNE_EXPORTS}"
else
    BASE_BS="${BASE_BS:-8}"
    BASE_ACCUM="${BASE_ACCUM:-$(( (TARGET_GLOBAL_TOKENS + NUM_GPUS * BASE_BS * SEQ_LEN - 1) / (NUM_GPUS * BASE_BS * SEQ_LEN) ))}"
    if [ "${BASE_ACCUM}" -lt 1 ]; then BASE_ACCUM=1; fi
    SFT_BS="${SFT_BS:-4}"
    SFT_ACCUM="${SFT_ACCUM:-$(( (SFT_TARGET_BS + NUM_GPUS * SFT_BS - 1) / (NUM_GPUS * SFT_BS) ))}"
    if [ "${SFT_ACCUM}" -lt 1 ]; then SFT_ACCUM=1; fi
fi

echo "========================================================================"
echo "Holonomy-LM N-GPU DDP Launcher (Shared-GPU Safe Mode)"
echo "  NUM_GPUS=${NUM_GPUS} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-ALL}) | PORT=${MASTER_PORT}"
echo "  PRESET=${PRESET} | VOCAB=${VOCAB_SIZE} | DATA_DIR=${DATA_DIR} | SFT=${SFT_DATASET}"
echo "  BASE: micro_bs=${BASE_BS} x accum=${BASE_ACCUM} x ${NUM_GPUS} GPUs x seq=${SEQ_LEN} = $((BASE_BS * BASE_ACCUM * NUM_GPUS * SEQ_LEN)) tok/step"
echo "  SFT : micro_bs=${SFT_BS} x accum=${SFT_ACCUM} x ${NUM_GPUS} GPUs x max_len=${SFT_MAX_LEN} = $((SFT_BS * SFT_ACCUM * NUM_GPUS)) seqs/step"
echo "  ARCHS: ${ARCHS[*]}"
echo "========================================================================"

if [ "${RUN_SCALING}" = "1" ]; then
    echo ">>> [Optional Stage 2] Profiling VRAM & Throughput Scaling (512 -> 8192) on GPU 0..."
    python scripts/eval_suite.py \
        --mode scaling \
        --preset "${PRESET}" \
        --archs "${ARCHS[@]}" \
        --eval-lengths 512 1024 2048 4096 8192 \
        --batch-size 2 \
        --grad-checkpoint \
        --bf16 \
        --device cuda \
        --out "runs/scaling_${PRESET}.json"
fi

for ARCH in "${ARCHS[@]}"; do
    BASE_OUT="runs/base_${PRESET}_${ARCH}"
    SFT_OUT="runs/sft_${PRESET}_${ARCH}"

    echo "========================================================================"
    echo ">>> [Base Pretrain V5] ${NUM_GPUS}-GPU DDP All-Reduce: ${ARCH} (${PRESET}, lr=${BASE_LR})"
    echo "========================================================================"
    if [ "${NUM_GPUS}" -gt 1 ]; then
        torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}" scripts/train_base.py \
            --arch "${ARCH}" --preset "${PRESET}" --data-dir "${DATA_DIR}" \
            --seq-len "${SEQ_LEN}" --eval-lengths 512 1024 2048 4096 \
            --batch-size "${BASE_BS}" --grad-accum "${BASE_ACCUM}" \
            --steps "${BASE_STEPS}" --eval-every 1000 --lr "${BASE_LR}" --wilson-weight 0.01 --ponder-weight 0.05 \
            --bf16 --grad-checkpoint --out-dir "${BASE_OUT}"
    else
        python scripts/train_base.py \
            --arch "${ARCH}" --preset "${PRESET}" --data-dir "${DATA_DIR}" \
            --seq-len "${SEQ_LEN}" --eval-lengths 512 1024 2048 4096 \
            --batch-size "${BASE_BS}" --grad-accum "${BASE_ACCUM}" \
            --steps "${BASE_STEPS}" --eval-every 1000 --lr "${BASE_LR}" --wilson-weight 0.01 --ponder-weight 0.05 \
            --bf16 --grad-checkpoint --out-dir "${BASE_OUT}"
    fi

    python scripts/eval_suite.py \
        --mode base_eval \
        --ckpt "${BASE_OUT}/base_latest.pt" \
        --data-dir "${DATA_DIR}" \
        --eval-lengths 512 1024 2048 4096 \
        --batch-size 1 --bf16 --device cuda \
        --out "${BASE_OUT}/eval_base.json"

    echo "========================================================================"
    echo ">>> [SFT V4] ${NUM_GPUS}-GPU DDP All-Reduce (${SFT_DATASET}): ${ARCH} (${PRESET})"
    echo "========================================================================"
    if [ "${NUM_GPUS}" -gt 1 ]; then
        torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}" scripts/train_sft.py \
            --base-ckpt "${BASE_OUT}/base_latest.pt" \
            --sft-dataset "${SFT_DATASET}" --max-samples "${SFT_MAX_SAMPLES}" --max-seq-len "${SFT_MAX_LEN}" \
            --batch-size "${SFT_BS}" --grad-accum "${SFT_ACCUM}" \
            --epochs 2 --lr 8e-5 --wilson-weight 0.01 --ponder-weight 0.05 \
            --bf16 --grad-checkpoint --out-dir "${SFT_OUT}"
    else
        python scripts/train_sft.py \
            --base-ckpt "${BASE_OUT}/base_latest.pt" \
            --sft-dataset "${SFT_DATASET}" --max-samples "${SFT_MAX_SAMPLES}" --max-seq-len "${SFT_MAX_LEN}" \
            --batch-size "${SFT_BS}" --grad-accum "${SFT_ACCUM}" \
            --epochs 2 --lr 8e-5 --wilson-weight 0.01 --ponder-weight 0.05 \
            --bf16 --grad-checkpoint --out-dir "${SFT_OUT}"
    fi

    python scripts/eval_suite.py \
        --mode sft_eval \
        --ckpt "${SFT_OUT}/sft_latest.pt" \
        --sft-dataset gsm8k --num-gen-eval 64 --bf16 --device cuda \
        --out "${SFT_OUT}/eval_sft_gsm8k.json"
done

if [ "${RUN_SHOWCASE}" = "1" ]; then
    echo "========================================================================"
    echo ">>> [Stage 2.5] Running 7-Category Diverse Real-Case I/O Showcase..."
    echo "========================================================================"
    python scripts/eval_showcase.py \
        --runs-dir runs \
        --max-new-tokens 140 \
        --rep-penalty 1.15 \
        --bf16 \
        --device cuda \
        --out-dir runs
fi

META_CKPT_ARG=()
META_BASE_ARCH=""
for _cand_a in "${ARCHS[@]}"; do
    if [[ "${_cand_a}" == holonomy* ]] && [ -f "runs/base_${PRESET}_${_cand_a}/base_latest.pt" ]; then
        META_BASE_ARCH="${_cand_a}"
        break
    fi
done
if [ -z "${META_BASE_ARCH}" ]; then
    for _cand_a in holonomy_v6 holonomy_full; do
        if [ -f "runs/base_${PRESET}_${_cand_a}/base_latest.pt" ]; then
            META_BASE_ARCH="${_cand_a}"
            break
        fi
    done
fi
if [ "${RUN_META_TTT}" = "1" ] && [ -n "${META_BASE_ARCH}" ]; then
    META_OUT="runs/meta_ttt_${PRESET}_${META_BASE_ARCH}"
    echo "========================================================================"
    echo ">>> [Stage 2.55] V6 Bi-Level Momentum Meta-Curvature-TTT (${META_BASE_ARCH}, ${META_TTT_STEPS} steps)..."
    echo "========================================================================"
    if [ "${NUM_GPUS}" -gt 1 ]; then
        torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}" scripts/train_meta_ttt.py \
            --base-ckpt "runs/base_${PRESET}_${META_BASE_ARCH}/base_latest.pt" \
            --data-dir "${DATA_DIR}" \
            --steps "${META_TTT_STEPS}" --bf16 --out-dir "${META_OUT}"
    else
        python scripts/train_meta_ttt.py \
            --base-ckpt "runs/base_${PRESET}_${META_BASE_ARCH}/base_latest.pt" \
            --data-dir "${DATA_DIR}" \
            --steps "${META_TTT_STEPS}" --bf16 --out-dir "${META_OUT}"
    fi
    if [ -f "${META_OUT}/meta_ttt_latest.pt" ]; then
        META_CKPT_ARG=(--meta-ckpt "${META_OUT}/meta_ttt_latest.pt")
    fi
fi

if [ "${RUN_TTT}" = "1" ]; then
    echo "========================================================================"
    echo ">>> [Stage 2.6] Running V5 Multi-Scale Curvature-TTT + Meta-TTT Benchmark..."
    echo "========================================================================"
    python scripts/eval_curvature_ttt.py \
        --runs-dir runs \
        --ckpt-prefix "base_${PRESET}_" \
        --data-dir "${DATA_DIR}" \
        "${META_CKPT_ARG[@]}" \
        --bf16 \
        --device cuda \
        --out-dir runs
fi

if [ "${RUN_ARENA}" = "1" ]; then
    echo "========================================================================"
    echo ">>> [Stage 3] 5-Way State-Tracking + Dynamic-NIAH Arena (${ARENA_PRESET}, ${ARENA_STEPS} steps)..."
    echo "========================================================================"
    python scripts/run_state_arena.py \
        --task all \
        --archs "${ARCHS[@]}" \
        --preset "${ARENA_PRESET}" \
        --steps "${ARENA_STEPS}" \
        --batch-size 64 \
        --wilson-weight 0.01 --ponder-weight 0.05 \
        --bf16 \
        --device cuda \
        --out "runs/arena_5way_${ARENA_PRESET}.json"
fi

echo ">>> Generating unified Markdown comparison report..."
python scripts/summarize_results.py runs
echo "ALL ${NUM_GPUS}-GPU REAL-DATA BASE + SFT + EVAL EXPERIMENTS COMPLETE! See runs/SUMMARY.md"

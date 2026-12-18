#!/usr/bin/env bash
# ==============================================================================
# Holonomy-LM 2x24GB Dual-GPU (RTX 3090 / RTX 4090) Full Experimental Launcher
# Compares: holonomy_full, holonomy_pure, deltanet, mamba_ssm, llama_rope
# Stages:   1) Real Dataset Prep -> 2) Scaling Profile -> 3) Base Pretrain (DDP)
#           -> 4) SFT (DDP) -> 5) Full Base/SFT Evaluation & Summary Table
# ==============================================================================
set -euo pipefail

# Uncomment if your GPU server is in China for fast HuggingFace downloads:
# export HF_ENDPOINT=https://hf-mirror.com

export OMP_NUM_THREADS=4
export NCCL_DEBUG=WARN

PRESET="${PRESET:-base}"                 # small (~55M, fast) | base (~130M, flagship for 2x24GB!) | medium (~350M)
PRETRAIN_DATASET="${PRETRAIN_DATASET:-general_code_mix}"  # fineweb_edu | wikitext103 | tinystories | python_code | general_code_mix
MAX_TOKENS="${MAX_TOKENS:-150000000}"    # 150M tokens (~300MB uint16 shard)
BASE_STEPS="${BASE_STEPS:-6000}"         # ~400M token updates at 65K tok/step (adjust up for larger runs)
SEQ_LEN="${SEQ_LEN:-1024}"
BASE_BS="${BASE_BS:-8}"                  # per-GPU micro batch size (fits 24GB in BF16 + grad-ckpt)
BASE_ACCUM="${BASE_ACCUM:-4}"            # 2 GPUs * 8 * 4 * 1024 = 65,536 tokens/step!
SFT_DATASET="${SFT_DATASET:-sft_mix}"    # alpaca_cleaned | gsm8k | code_alpaca | sft_mix

HF_TOKENIZER="${HF_TOKENIZER:-}"         # Optional: e.g. gpt2, Qwen/Qwen2.5-0.5B, or local BPE path
DATA_DIR="${DATA_DIR:-data_cache/${PRETRAIN_DATASET}_bpe}"
ARCHS=(holonomy_full holonomy_pure deltanet mamba_ssm llama_rope)
mkdir -p runs

echo ">>> [Stage 0] Running unit tests..."
python tests/test_full_suite.py

echo ">>> [Stage 1] Preparing real BPE pretraining shards: ${PRETRAIN_DATASET} (${MAX_TOKENS} tokens)..."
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
fi

echo ">>> [Stage 2] Profiling VRAM & Throughput Scaling (512 -> 8192) on GPU 0..."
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

echo ">>> [Stage 3] Algorithmic & Code State-Tracking 5-Way Arena..."
python scripts/run_state_arena.py \
    --task all \
    --archs "${ARCHS[@]}" \
    --preset small \
    --steps 2500 \
    --batch-size 64 \
    --bf16 \
    --device cuda \
    --out "runs/arena_5way_small.json"

for ARCH in "${ARCHS[@]}"; do
    BASE_OUT="runs/base_${PRESET}_${ARCH}"
    SFT_OUT="runs/sft_${PRESET}_${ARCH}"

    echo "========================================================================"
    echo ">>> [Stage 4] 2x24GB DDP BASE PRETRAIN: ${ARCH} (${PRESET})"
    echo "========================================================================"
    torchrun --nproc_per_node=2 scripts/train_base.py \
        --arch "${ARCH}" \
        --preset "${PRESET}" \
        --data-dir "${DATA_DIR}" \
        --seq-len "${SEQ_LEN}" \
        --eval-lengths 512 1024 2048 4096 \
        --batch-size "${BASE_BS}" \
        --grad-accum "${BASE_ACCUM}" \
        --steps "${BASE_STEPS}" \
        --eval-every 1000 \
        --lr 4e-4 \
        --wilson-weight 0.03 \
        --bf16 \
        --grad-checkpoint \
        --out-dir "${BASE_OUT}"

    python scripts/eval_suite.py \
        --mode base_eval \
        --ckpt "${BASE_OUT}/base_latest.pt" \
        --data-dir "${DATA_DIR}" \
        --eval-lengths 512 1024 2048 4096 \
        --batch-size 4 \
        --bf16 \
        --device cuda \
        --out "${BASE_OUT}/eval_base.json"

    echo "========================================================================"
    echo ">>> [Stage 5] 2x24GB DDP SFT (${SFT_DATASET}): ${ARCH} (${PRESET})"
    echo "========================================================================"
    torchrun --nproc_per_node=2 scripts/train_sft.py \
        --base-ckpt "${BASE_OUT}/base_latest.pt" \
        --sft-dataset "${SFT_DATASET}" \
        --max-seq-len 1024 \
        --batch-size 4 \
        --grad-accum 4 \
        --epochs 2 \
        --lr 8e-5 \
        --wilson-weight 0.02 \
        --bf16 \
        --grad-checkpoint \
        --out-dir "${SFT_OUT}"

    python scripts/eval_suite.py \
        --mode sft_eval \
        --ckpt "${SFT_OUT}/sft_latest.pt" \
        --sft-dataset gsm8k \
        --num-gen-eval 64 \
        --bf16 \
        --device cuda \
        --out "${SFT_OUT}/eval_sft_gsm8k.json"
done

echo ">>> [Stage 6] Generating unified Markdown comparison report..."
python scripts/summarize_results.py runs
echo "ALL 2x24GB BASE + SFT + EVAL EXPERIMENTS COMPLETE! See runs/SUMMARY.md"

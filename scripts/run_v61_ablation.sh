#!/usr/bin/env bash
# ==============================================================================
# Holonomy-LM V6.1 Single-Factor Scientific Discrimination Suite
# (Full 4x24GB GPU-Saturated Mode — Zero Idle GPUs, Zero Train/Val Overlap!)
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
# Full 4x24GB RTX 3090 Saturation:
#   - Stage 1 (Arena): Launches up to N_GPUS architectures IN PARALLEL across cards 0..N-1
#     with bs=64, steps=2000 (full convergence, ~3x faster wall-clock: ~12-15 min total!).
#   - Stage 2 (Disjoint Zero-Overlap LM + Zero-Shot WikiText-103):
#     All N_GPUS in DDP All-Reduce with bs=16/gpu x accum=1 = 65,536 tok/step (no grad-ckpt
#     overhead on small -> ~12-14 GB/card peak VRAM, max Tensor Core saturation!).
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_v61_ablation.sh 2>&1 | tee runs/log_v61_ablation.txt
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

MASTER_PORT="${MASTER_PORT:-29511}"
ARENA_STEPS="${ARENA_STEPS:-2000}"
ARENA_BS="${ARENA_BS:-64}"
LM_PRESET="${LM_PRESET:-small}"                       # small (~57M) or base (~135M)
LM_TOKENS="${LM_TOKENS:-150000000}"                   # 150M strictly disjoint BPE tokens
LM_STEPS="${LM_STEPS:-2200}"                          # 2200 * 65536 = 144.2M tokens (~1 clean epoch!)
LM_DATA_DIR="${LM_DATA_DIR:-data_cache/general_code_mix_disjoint_150m_bpe}"
WIKI_DIR="${WIKI_DIR:-data_cache/wikitext103_bpe}"
OUT_ROOT="${OUT_ROOT:-runs/v61_ablation}"
RUN_STAGE1="${RUN_STAGE1:-1}"
RUN_STAGE2="${RUN_STAGE2:-1}"

# Full 24GB GPU saturation defaults (K=1 models use ~2x less VRAM than K=3 Core models!):
#   - small (57M): bs=16/gpu, NO grad-checkpoint (~12-14 GB/card, +35% faster backward!)
#   - base (135M): bs=16/gpu, WITH grad-checkpoint (~16-18 GB/card, accum=1 single All-Reduce!)
if [ "${LM_PRESET}" = "base" ]; then
    LM_BS="${LM_BS:-16}"
    LM_GRAD_CKPT="${LM_GRAD_CKPT:-1}"
else
    LM_BS="${LM_BS:-16}"
    LM_GRAD_CKPT="${LM_GRAD_CKPT:-0}"
fi
LM_ACCUM="${LM_ACCUM:-$(( (65536 + NUM_GPUS * LM_BS * 1024 - 1) / (NUM_GPUS * LM_BS * 1024) ))}"
if [ "${LM_ACCUM}" -lt 1 ]; then LM_ACCUM=1; fi

ARCHS=(
    ablate_deltanet
    ablate_dual_key
    ablate_abelian_so2
    ablate_spin4_all
    ablate_spin4_dual_fiber
    ablate_spin4_gauge_rope
)

mkdir -p "${OUT_ROOT}/arena_parts"

echo "========================================================================"
echo "Holonomy-LM V6.1 Single-Factor Discrimination Suite (Full-GPU Mode)"
echo "  GPUs (${NUM_GPUS}) : ${GPU_LIST[*]}"
echo "  Stage 1 Arena : bs=${ARENA_BS} | steps=${ARENA_STEPS} | parallel=${NUM_GPUS} archs/wave"
echo "  Stage 2 LM    : preset=${LM_PRESET} | bs=${LM_BS}/gpu x accum=${LM_ACCUM} x ${NUM_GPUS} GPUs = $((LM_BS * LM_ACCUM * NUM_GPUS * 1024)) tok/step | ckpt=${LM_GRAD_CKPT} | steps=${LM_STEPS}"
echo "  Disjoint Data : ${LM_DATA_DIR} (${LM_TOKENS} tokens)"
echo "========================================================================"

echo ">>> [Stage 0] Running V6.1 Strict P0 Verification & Triton GPU Self-Check..."
CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python tests/test_full_suite.py
CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python tests/test_curvature_ttt.py
CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python tests/test_meta_ttt.py
CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python tests/test_triton_kernel.py

if [ "${RUN_STAGE1}" = "1" ]; then
    echo "========================================================================"
    echo ">>> [Stage 1] 6-Way Single-Factor Arena (Parallel across ${NUM_GPUS} GPUs, bs=${ARENA_BS}, steps=${ARENA_STEPS})"
    echo "========================================================================"
    idx=0
    while [ "${idx}" -lt "${#ARCHS[@]}" ]; do
        pids=()
        wave_archs=()
        for ((g=0; g<NUM_GPUS && idx<${#ARCHS[@]}; g++)); do
            ARCH="${ARCHS[${idx}]}"
            GPU_ID="${GPU_LIST[${g}]}"
            LOG_F="${OUT_ROOT}/arena_parts/log_${ARCH}.txt"
            JSON_F="${OUT_ROOT}/arena_parts/${ARCH}.json"
            echo "  [Launch] GPU ${GPU_ID} -> ${ARCH} (log: ${LOG_F})"
            CUDA_VISIBLE_DEVICES="${GPU_ID}" python scripts/run_state_arena.py \
                --task all \
                --archs "${ARCH}" \
                --preset tiny \
                --steps "${ARENA_STEPS}" \
                --batch-size "${ARENA_BS}" \
                --wilson-weight 0.0 --ponder-weight 0.0 \
                --bf16 --device cuda \
                --out "${JSON_F}" > "${LOG_F}" 2>&1 &
            pids+=("$!")
            wave_archs+=("${ARCH}")
            idx=$((idx + 1))
        done
        echo "  [Wait] Running wave in parallel: ${wave_archs[*]} ..."
        for p_i in "${!pids[@]}"; do
            if ! wait "${pids[${p_i}]}"; then
                echo "ERROR: Arena failed for ${wave_archs[${p_i}]}! Tail of log:"
                tail -n 40 "${OUT_ROOT}/arena_parts/log_${wave_archs[${p_i}]}.txt" || true
                exit 1
            fi
            echo "  [Done] ${wave_archs[${p_i}]} finished cleanly!"
        done
    done

    # Merge all 6 per-arch JSON files into one unified arena_6way_single_factor.json!
    python - "${OUT_ROOT}" "${ARCHS[@]}" <<'PYEOF'
import json, sys
from pathlib import Path

out_root = Path(sys.argv[1])
archs = sys.argv[2:]
merged = {"device": "cuda", "preset": "tiny", "tasks": {}}
for a in archs:
    p = out_root / "arena_parts" / f"{a}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    for tname, tval in d["tasks"].items():
        if tname not in merged["tasks"]:
            merged["tasks"][tname] = {
                "train_len": tval["train_len"],
                "eval_lengths": tval["eval_lengths"],
                "archs": {},
            }
        merged["tasks"][tname]["archs"][a] = tval["archs"][a]

out_json = out_root / "arena_6way_single_factor.json"
out_json.write_text(json.dumps(merged, indent=2), encoding="utf-8")
print(f"[MERGED] Unified 6-Way Arena saved -> {out_json}")
PYEOF
fi

if [ "${RUN_STAGE2}" = "1" ]; then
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

    CKPT_FLAG=()
    if [ "${LM_GRAD_CKPT}" = "1" ]; then
        CKPT_FLAG=(--grad-checkpoint)
    fi

    for ARCH in "${ARCHS[@]}"; do
        RUN_DIR="${OUT_ROOT}/lm_${LM_PRESET}_${ARCH}"
        echo "------------------------------------------------------------------------"
        echo ">>> [Disjoint LM] ${ARCH} (${LM_PRESET}, ${NUM_GPUS} GPUs, bs=${LM_BS}x${LM_ACCUM}, ckpt=${LM_GRAD_CKPT}, steps=${LM_STEPS})"
        echo "------------------------------------------------------------------------"
        if [ "${NUM_GPUS}" -gt 1 ]; then
            torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}" scripts/train_base.py \
                --arch "${ARCH}" --preset "${LM_PRESET}" --data-dir "${LM_DATA_DIR}" \
                --seq-len 1024 --eval-lengths 512 1024 2048 4096 \
                --batch-size "${LM_BS}" --grad-accum "${LM_ACCUM}" \
                --steps "${LM_STEPS}" --eval-every 1100 --lr 4e-4 --wilson-weight 0.0 --ponder-weight 0.0 \
                --bf16 "${CKPT_FLAG[@]}" --out-dir "${RUN_DIR}"
        else
            python scripts/train_base.py \
                --arch "${ARCH}" --preset "${LM_PRESET}" --data-dir "${LM_DATA_DIR}" \
                --seq-len 1024 --eval-lengths 512 1024 2048 4096 \
                --batch-size "${LM_BS}" --grad-accum "${LM_ACCUM}" \
                --steps "${LM_STEPS}" --eval-every 1100 --lr 4e-4 --wilson-weight 0.0 --ponder-weight 0.0 \
                --bf16 "${CKPT_FLAG[@]}" --out-dir "${RUN_DIR}"
        fi

        CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/eval_suite.py \
            --mode base_eval \
            --ckpt "${RUN_DIR}/base_latest.pt" \
            --data-dir "${LM_DATA_DIR}" \
            --eval-lengths 512 1024 2048 4096 \
            --batch-size 4 --bf16 --device cuda \
            --out "${RUN_DIR}/eval_disjoint_id.json"

        if [ -f "${WIKI_DIR}/val.bin" ]; then
            CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/eval_suite.py \
                --mode base_eval \
                --ckpt "${RUN_DIR}/base_latest.pt" \
                --data-dir "${WIKI_DIR}" \
                --eval-lengths 1024 4096 \
                --batch-size 4 --bf16 --device cuda \
                --out "${RUN_DIR}/eval_zeroshot_wikitext.json"
        fi
    done
fi

# Generate unified V61_SUMMARY.md report!
python - "${OUT_ROOT}" "${LM_PRESET}" "${ARCHS[@]}" <<'PYEOF'
import json, sys
from pathlib import Path

out_root = Path(sys.argv[1])
lm_preset = sys.argv[2]
archs = sys.argv[3:]
lines = ["# Holonomy-LM V6.1 Single-Factor Scientific Discrimination Report", ""]

audit_p = out_root / "data_audit.json"
if audit_p.is_file():
    ad = json.loads(audit_p.read_text(encoding="utf-8"))
    lines.append(
        f"- **Data Audit**: `exact_doc_overlap = {ad['exact_doc_overlap']}` | "
        f"`train_docs = {ad['train_docs_checked']}` | `val_docs = {ad['val_docs_checked']}` | "
        f"`train_sha256 = {ad['train_sha256'][:16]}...` | `val_sha256 = {ad['val_sha256'][:16]}...`"
    )
    lines.append("")

arena_p = out_root / "arena_6way_single_factor.json"
if arena_p.is_file():
    ar = json.loads(arena_p.read_text(encoding="utf-8"))
    lines.append("## 1. 6-Way Single-Factor State-Tracking Arena (K=1, Identical Decay 1.5..7.5, Identical SWA)")
    lines.append("")
    for tname, tdata in ar["tasks"].items():
        lens = tdata["eval_lengths"]
        lines.append(f"### Task: `{tname}` (train_L={tdata['train_len']})")
        lines.append("")
        hdr = "| Arch | Params | Time(s) | " + " | ".join(f"L={L}" for L in lens) + " |"
        sep = "| :--- | :---: | :---: | " + " | ".join(":---:" for _ in lens) + " |"
        lines.extend([hdr, sep])
        for a in archs:
            if a not in tdata["archs"]:
                continue
            r = tdata["archs"][a]
            vals = " | ".join(f"{r['eval_acc_pct'].get(str(L), 0.0):.1f}%" for L in lens)
            lines.append(f"| `{a}` | {r['params']:,} | {r['train_time_s']:.1f} | {vals} |")
        if tname == "var_exec_blind":
            lines.append("")
            lines.append("**`var_exec_blind` Strict All-4 Exact Match & Order-Swap Non-Commutativity EM:**")
            lines.append("")
            hdr2 = "| Arch | " + " | ".join(f"All4 L={L}" for L in lens) + " | " + " | ".join(f"Swap L={L}" for L in lens) + " |"
            sep2 = "| :--- | " + " | ".join(":---:" for _ in lens) + " | " + " | ".join(":---:" for _ in lens) + " |"
            lines.extend([hdr2, sep2])
            for a in archs:
                if a not in tdata["archs"]:
                    continue
                r = tdata["archs"][a]
                v1 = " | ".join(f"{r.get('exact_all4_pct', {}).get(str(L), 0.0):.1f}%" for L in lens)
                v2 = " | ".join(f"{r.get('order_swap_em_pct', {}).get(str(L), 0.0):.1f}%" for L in lens)
                lines.append(f"| `{a}` | {v1} | {v2} |")
        lines.append("")

lm_rows = []
for a in archs:
    rdir = out_root / f"lm_{lm_preset}_{a}"
    id_p = rdir / "eval_disjoint_id.json"
    tr_p = rdir / "base_results.json"
    wk_p = rdir / "eval_zeroshot_wikitext.json"
    if not id_p.is_file():
        continue
    id_d = json.loads(id_p.read_text(encoding="utf-8"))
    tr_d = json.loads(tr_p.read_text(encoding="utf-8")) if tr_p.is_file() else {}
    wk_d = json.loads(wk_p.read_text(encoding="utf-8")) if wk_p.is_file() else {}
    ppls = id_d.get("ood_ppls", {})
    wppls = wk_d.get("ood_ppls", {})
    tok_s = tr_d.get("history", [{}])[-1].get("tok_s", 0.0) if tr_d.get("history") else 0.0
    vram = tr_d.get("peak_vram_mb", 0.0)
    lm_rows.append(
        f"| `{a}` | {id_d['params']:,} | {tok_s:,.0f} | {vram:.0f} | "
        f"{ppls.get('512', 0):.3f} | {ppls.get('1024', 0):.3f} | {ppls.get('2048', 0):.3f} | {ppls.get('4096', 0):.3f} | "
        f"{wppls.get('1024', 0):.2f} | {wppls.get('4096', 0):.2f} |"
    )

if lm_rows:
    lines.append(f"## 2. Strictly Disjoint Zero-Overlap LM (`{lm_preset}`) + Zero-Shot WikiText-103")
    lines.append("")
    lines.append("| Arch | Params | tok/s | VRAM (MB) | ID L=512 | ID L=1024 | ID L=2048 | ID L=4096 | Wiki L=1024 | Wiki L=4096 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    lines.extend(lm_rows)
    lines.append("")

md_path = out_root / "V61_SUMMARY.md"
md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"[DONE] Saved unified report -> {md_path.resolve()}")
print("\n".join(lines))
PYEOF

echo "========================================================================"
echo "ALL V6.1 SINGLE-FACTOR DISCRIMINATION EXPERIMENTS COMPLETE!"
echo "See: ${OUT_ROOT}/V61_SUMMARY.md"
echo "========================================================================"

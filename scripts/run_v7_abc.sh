#!/usr/bin/env bash
# ==============================================================================
# Holonomy-LM V7-Continuous Golden A / B / C Verification Suite
#
# Tests the frozen 3-tier mathematical hypothesis cleanly with ZERO confounders:
#   - Arch A (`v7_open_a`)      : Open-loop V6.2 baseline (gamma == 0)
#   - Arch B (`v7_framefree_b`) : Param-matched frame-free negative control z_t = u^T p
#   - Arch C (`v7_closed_c`)    : True closed-loop z_t = u^T C_{t-1} p (gamma_0 = 0.05)
#   - Arch C0 (`v7_closed_c_g0`): Init ablation with exact gamma_0 = 0.0 (Stage 1)
#
# Stages (all resume-safe / auto-skipping completed JSONs!):
#   Stage 0   : V7 unit tests + full regression suite + Triton V7 GPU exactness & bench (~30s)
#   Stage 0.5 : Optional 3-min full-sample (eval_batches=64/128) 136M backfill if ckpts exist
#   Stage 1   : 5M 4-Task V7 Mechanism Arena (parallel across GPUs, ~15-20 min):
#                 cond_a5 (+ 4-way SO(4) Counter-Condition Swap!)
#                 dyn_alias_quad (+ 4-way Counterfactual Quadruplet EM!)
#                 mqar_overwrite (flat memory preservation)
#                 var_exec_blind_short (All-4 EM & Order-Swap EM)
#   Stage 2   : 57M Strictly Disjoint Zero-Overlap Real LM A / B / C (~45 min on 4 GPUs)
#                 + Large-sample ID (64 batches) & Full WikiText-103 OOD (128 batches)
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
    CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python tests/test_v7_closed_loop.py
    CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python tests/test_full_suite.py
    CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python tests/test_triton_kernel.py
fi

# ------------------------------------------------------------------------------
# Stage 0.5: Optional 3-Minute Full-Sample 136M Backfill (Eliminates eval_batches=8 noise!)
# ------------------------------------------------------------------------------
BASE136_ROOT="runs/v62_scale_base"
BASE136_DATA="data_cache/general_code_mix_disjoint_600m_bpe"
if [ "${RUN_136M_BACKFILL}" = "1" ] && [ -s "${BASE136_ROOT}/base_base_holonomy_v62/base_latest.pt" ] && [ -s "${WIKI_DIR}/val.bin" ]; then
    echo "========================================================================"
    echo ">>> [Stage 0.5] 136M Full-Sample Backfill (64 ID batches + 128 Wiki batches)"
    echo "========================================================================"
    mkdir -p "${OUT_ROOT}/base136_full_eval"
    for A136 in holonomy_v62 deltanet_hybrid llama_rope; do
        CK="${BASE136_ROOT}/base_base_${A136}/base_latest.pt"
        [ -s "${CK}" ] || continue
        ID_OUT="${OUT_ROOT}/base136_full_eval/id64_${A136}.json"
        WK_OUT="${OUT_ROOT}/base136_full_eval/wiki128_${A136}.json"
        if [ ! -s "${ID_OUT}" ] && [ -s "${BASE136_DATA}/val.bin" ]; then
            echo "  [136M ID-64] ${A136}..."
            CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/eval_suite.py \
                --mode base_eval --ckpt "${CK}" --data-dir "${BASE136_DATA}" \
                --eval-lengths 512 1024 2048 4096 --batch-size 4 --eval-batches 64 --bf16 --device cuda \
                --out "${ID_OUT}"
        fi
        if [ ! -s "${WK_OUT}" ]; then
            echo "  [136M Wiki-128] ${A136}..."
            CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/eval_suite.py \
                --mode base_eval --ckpt "${CK}" --data-dir "${WIKI_DIR}" \
                --eval-lengths 1024 4096 --batch-size 2 --eval-batches 128 --bf16 --device cuda \
                --out "${WK_OUT}"
        fi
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
        echo "  [Wait] Running wave in parallel: ${tags[*]} ..."
        for idx in "${!pids[@]}"; do
            wait "${pids[$idx]}"
            echo "      [Done] ${tags[$idx]}"
        done
        pids=()
        tags=()
    }

    slot=0
    for TASK in "${ARENA_TASKS[@]}"; do
        for ARCH in "${ARENA_ARCHS[@]}"; do
            TAG="${ARCH}__${TASK}"
            JSON_F="${OUT_ROOT}/arena_parts/${TAG}.json"
            LOG_F="${OUT_ROOT}/arena_parts/log_${TAG}.txt"
            if [ -s "${JSON_F}" ]; then
                echo "  [Skip] ${TAG} already exists."
                continue
            fi
            GPU_ID="${GPU_LIST[$slot]}"
            echo "  [Launch] GPU ${GPU_ID} -> ${ARCH} on ${TASK}"
            CUDA_VISIBLE_DEVICES="${GPU_ID}" python scripts/run_state_arena.py \
                --task "${TASK}" \
                --archs "${ARCH}" \
                --preset "${ARENA_PRESET}" \
                --steps "${ARENA_STEPS}" \
                --batch-size "${ARENA_BS}" \
                --seed "${ARENA_SEED}" \
                --wilson-weight 0.0 --ponder-weight 0.0 \
                --bf16 --device cuda \
                --out "${JSON_F}" > "${LOG_F}" 2>&1 &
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
    if [ ! -s "${LM_DATA_DIR}/train.bin" ] || [ ! -s "${LM_DATA_DIR}/val.bin" ] || [ ! -s "${LM_DATA_DIR}/meta.json" ]; then
        rm -f "${LM_DATA_DIR}/train.bin" "${LM_DATA_DIR}/val.bin" "${LM_DATA_DIR}/meta.json"
        python scripts/prepare_data.py --dataset general_code_mix --max-tokens 150000000 --out-dir "${LM_DATA_DIR}"
    fi
    if [ ! -s "${WIKI_DIR}/val.bin" ]; then
        rm -f "${WIKI_DIR}/val.bin" "${WIKI_DIR}/train.bin" "${WIKI_DIR}/meta.json"
        python scripts/prepare_data.py --dataset wikitext103_val --max-tokens 1000000 --out-dir "${WIKI_DIR}"
    fi

    CKPT_FLAG=()
    if [ "${GRAD_CKPT}" = "1" ]; then
        CKPT_FLAG=(--grad-checkpoint)
    fi

    for ARCH in v7_open_a v7_framefree_b v7_closed_c; do
        RDIR="${OUT_ROOT}/lm_${LM_PRESET}_${ARCH}"
        if [ -s "${RDIR}/eval_disjoint_id64.json" ] && [ -s "${RDIR}/eval_zeroshot_wiki128.json" ]; then
            echo ">>> [Skip] ${ARCH} (${LM_PRESET}) already trained & evaluated."
            continue
        fi
        mkdir -p "${RDIR}"
        if [ ! -s "${RDIR}/base_results.json" ]; then
            echo "------------------------------------------------------------------------"
            echo ">>> [V7 LM] ${ARCH} (${LM_PRESET}, ${NUM_GPUS} GPUs, steps=${LM_STEPS})"
            echo "------------------------------------------------------------------------"
            if [ "${NUM_GPUS}" -gt 1 ]; then
                torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}" scripts/train_base.py \
                    --arch "${ARCH}" --preset "${LM_PRESET}" --data-dir "${LM_DATA_DIR}" \
                    --seq-len 1024 --eval-lengths 512 1024 2048 4096 \
                    --batch-size "${LM_BS}" --grad-accum "${LM_ACCUM}" \
                    --steps "${LM_STEPS}" --eval-every $(( LM_STEPS / 2 )) \
                    --lr 6e-4 --wilson-weight 0.0 --ponder-weight 0.0 \
                    --bf16 "${CKPT_FLAG[@]}" --out-dir "${RDIR}"
            else
                python scripts/train_base.py \
                    --arch "${ARCH}" --preset "${LM_PRESET}" --data-dir "${LM_DATA_DIR}" \
                    --seq-len 1024 --eval-lengths 512 1024 2048 4096 \
                    --batch-size "${LM_BS}" --grad-accum "${LM_ACCUM}" \
                    --steps "${LM_STEPS}" --eval-every $(( LM_STEPS / 2 )) \
                    --lr 6e-4 --wilson-weight 0.0 --ponder-weight 0.0 \
                    --bf16 "${CKPT_FLAG[@]}" --out-dir "${RDIR}"
            fi
        fi

        CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/eval_suite.py \
            --mode base_eval --ckpt "${RDIR}/base_latest.pt" --data-dir "${LM_DATA_DIR}" \
            --eval-lengths 512 1024 2048 4096 --batch-size 4 --eval-batches 64 --bf16 --device cuda \
            --out "${RDIR}/eval_disjoint_id64.json"

        CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python scripts/eval_suite.py \
            --mode base_eval --ckpt "${RDIR}/base_latest.pt" --data-dir "${WIKI_DIR}" \
            --eval-lengths 1024 4096 --batch-size 2 --eval-batches 128 --bf16 --device cuda \
            --out "${RDIR}/eval_zeroshot_wiki128.json"
    done
fi

# ------------------------------------------------------------------------------
# Stage 3: Auto-Generate Unified Markdown Scientific Report
# ------------------------------------------------------------------------------
python - "${OUT_ROOT}" "${LM_PRESET}" <<'PYEOF'
import json, sys
from pathlib import Path

out_root = Path(sys.argv[1])
lm_preset = sys.argv[2]
lines = [
    "# Holonomy-LM V7-Continuous Golden A / B / C Experiment Report",
    "",
]

# 0. Optional 136M Full-Sample Backfill
b136 = out_root / "base136_full_eval"
if b136.is_dir() and any(b136.glob("*.json")):
    lines.extend([
        "## 0. 136M Base Large-Sample Backfill (64 ID batches / 128 WikiText batches)",
        "",
        "| Arch | Params | ID 512 | ID 1024 | ID 2048 | ID 4096 | Wiki 1024 | Wiki 4096 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for a in ("holonomy_v62", "deltanet_hybrid", "llama_rope"):
        idp = b136 / f"id64_{a}.json"
        wkp = b136 / f"wiki128_{a}.json"
        if not idp.is_file() and not wkp.is_file():
            continue
        idd = json.loads(idp.read_text(encoding="utf-8")) if idp.is_file() else {}
        wkd = json.loads(wkp.read_text(encoding="utf-8")) if wkp.is_file() else {}
        p = idd.get("ood_ppls", {})
        w = wkd.get("ood_ppls", {})
        params = idd.get("params", wkd.get("params", 0))
        lines.append(
            f"| `{a}` | {params:,} | {p.get('512', 0):.3f} | {p.get('1024', 0):.3f} | "
            f"{p.get('2048', 0):.3f} | {p.get('4096', 0):.3f} | {w.get('1024', 0):.2f} | {w.get('4096', 0):.2f} |"
        )
    lines.append("")

# 1. Stage 1 Arena Summary
ap = out_root / "arena_parts"
tasks = ["cond_a5", "dyn_alias_quad", "mqar_overwrite", "var_exec_blind_short"]
archs = ["v7_open_a", "v7_framefree_b", "v7_closed_c", "v7_closed_c_g0"]
merged_arena = {"tasks": {}}

lines.append("## 1. 5M 4-Task V7 Mechanism Arena (A / B / C / C0)")
lines.append("")
for t in tasks:
    found = {}
    eval_ls = []
    for a in archs:
        fp = ap / f"{a}__{t}.json"
        if fp.is_file():
            d = json.loads(fp.read_text(encoding="utf-8"))
            if t in d.get("tasks", {}):
                td = d["tasks"][t]
                eval_ls = td.get("eval_lengths", eval_ls)
                if a in td.get("archs", {}):
                    found[a] = td["archs"][a]
    if not found:
        continue
    merged_arena["tasks"][t] = {"eval_lengths": eval_ls, "archs": found}
    lines.append(f"### Task: `{t}` (eval_L={eval_ls})")
    lines.append("")
    hdr = "| Arch | Params | Time(s) | " + " | ".join(f"Acc L={L}" for L in eval_ls)
    sep = "| :--- | :---: | :---: | " + " | ".join(":---:" for _ in eval_ls)
    has_em = any(v.get("exact_all4_pct") for v in found.values())
    has_quad = any(v.get("quadruplet_em_pct") for v in found.values())
    has_swap = any(v.get("order_swap_em_pct") for v in found.values())
    if has_em:
        hdr += " | " + " | ".join(f"EM L={L}" for L in eval_ls[:2])
        sep += " | " + " | ".join(":---:" for _ in eval_ls[:2])
    if has_quad:
        hdr += f" | QuadEM L={eval_ls[0]}"
        sep += " | :---:"
    if has_swap:
        hdr += f" | SwapEM L={eval_ls[0]}"
        sep += " | :---:"
    lines.extend([hdr + " |", sep + " |"])
    for a in archs:
        if a not in found:
            continue
        v = found[a]
        accs = v.get("eval_acc_pct", {})
        row = f"| `{a}` | {v['params']:,} | {v['train_time_s']:.1f} | " + " | ".join(f"{accs.get(str(L), 0):.1f}%" for L in eval_ls)
        if has_em:
            ems = v.get("exact_all4_pct", {})
            row += " | " + " | ".join(f"{ems.get(str(L), 0):.1f}%" for L in eval_ls[:2])
        if has_quad:
            row += f" | {v.get('quadruplet_em_pct', {}).get(str(eval_ls[0]), 0):.1f}%"
        if has_swap:
            row += f" | {v.get('order_swap_em_pct', {}).get(str(eval_ls[0]), 0):.1f}%"
        lines.append(row + " |")
    lines.append("")

    # Print 4-way SO(4) Causal Intervention Table for cond_a5!
    if t == "cond_a5":
        ci_rows = []
        for a in archs:
            if a in found and found[a].get("causal_interventions"):
                for lk, cv in found[a]["causal_interventions"].items():
                    ci_rows.append(
                        f"| `{a}` | L={lk} | {cv.get('clean_em_pct', 0):.1f}% | "
                        f"{cv.get('zero_gamma_em_pct', 0):.1f}% | {cv.get('identity_frame_em_pct', 0):.1f}% | "
                        f"{cv.get('same_cond_swap_em_pct', 0):.1f}% | {cv.get('counter_cond_orig_em_pct', 0):.1f}% | "
                        f"**{cv.get('counter_cond_flip_em_pct', 0):.1f}%** |"
                    )
        if ci_rows:
            lines.extend([
                "#### 4-Way SO(4) Read-Port Causal Intervention (`cond_a5`)",
                "",
                "| Arch | Len | Clean EM | Zero-Gamma EM | Identity-Frame EM | Same-Cond Swap EM | Counter-Swap Orig EM | **Counter-Swap Flip EM** |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                *ci_rows,
                "",
            ])

    # Print Emergent Geometric Compatibility stats!
    g_rows = []
    for a in archs:
        if a in found and found[a].get("v7_geom_stats"):
            gs = found[a]["v7_geom_stats"]
            g_rows.append(
                f"| `{a}` | {gs.get('compat_ratio', 0):.4f} | {gs.get('compat_ratio_rand', 0):.4f} | "
                f"{gs.get('compat_alignment', 0):+.4f} | {100*gs.get('diffeo_exact_frac', 0):.1f}% | "
                f"{100*gs.get('goldilocks_frac', 0):.1f}% | {gs.get('jacobian_mean', 1):.4f} +/- {gs.get('jacobian_std', 0):.4f} | "
                f"{gs.get('gamma_abs_mean', 0):.4f} |"
            )
    if g_rows:
        lines.extend([
            f"#### Emergent Geometric Compatibility Telemetry (`{t}`)",
            "",
            "| Arch | `||A^T u||/||A||` | Rand Baseline | Alignment Gap | Diffeo Exact (%) | Goldilocks (%) | Jacobian `J` | Mean `|gamma|` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            *g_rows,
            "",
        ])

(out_root / "arena_v7_merged.json").write_text(json.dumps(merged_arena, indent=2), encoding="utf-8")

# 2. Stage 2 Real LM Summary
lm_rows = []
lm_geom_rows = []
for a in ("v7_open_a", "v7_framefree_b", "v7_closed_c"):
    rdir = out_root / f"lm_{lm_preset}_{a}"
    idp = rdir / "eval_disjoint_id64.json"
    wkp = rdir / "eval_zeroshot_wiki128.json"
    trp = rdir / "base_results.json"
    if not idp.is_file():
        continue
    idd = json.loads(idp.read_text(encoding="utf-8"))
    wkd = json.loads(wkp.read_text(encoding="utf-8")) if wkp.is_file() else {}
    trd = json.loads(trp.read_text(encoding="utf-8")) if trp.is_file() else {}
    p = idd.get("ood_ppls", {})
    w = wkd.get("ood_ppls", {})
    tok_s = trd.get("history", [{}])[-1].get("tok_s", 0.0) if trd.get("history") else 0.0
    lm_rows.append(
        f"| `{a}` | {idd['params']:,} | {tok_s:,.0f} | {trd.get('peak_vram_mb', 0):.0f} | "
        f"{p.get('512', 0):.3f} | {p.get('1024', 0):.3f} | {p.get('2048', 0):.3f} | {p.get('4096', 0):.3f} | "
        f"{w.get('1024', 0):.2f} | {w.get('4096', 0):.2f} |"
    )
    gs = idd.get("v7_geom_stats", {}).get("mean", {})
    if gs:
        lm_geom_rows.append(
            f"| `{a}` | {gs.get('compat_ratio', 0):.4f} | {gs.get('compat_ratio_rand', 0):.4f} | "
            f"{gs.get('compat_alignment', 0):+.4f} | {100*gs.get('diffeo_exact_frac', 0):.1f}% | "
            f"{100*gs.get('goldilocks_frac', 0):.1f}% | {gs.get('jacobian_mean', 1):.4f} +/- {gs.get('jacobian_std', 0):.4f} | "
            f"{gs.get('gamma_abs_mean', 0):.4f} |"
        )

if lm_rows:
    lines.extend([
        f"## 2. Strictly Disjoint Real LM Golden A / B / C (`{lm_preset}`, 64 ID / 128 Wiki batches)",
        "",
        "| Arch | Params | tok/s | VRAM (MB) | ID 512 | ID 1024 | ID 2048 | ID 4096 | Wiki 1024 | Wiki 4096 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *lm_rows,
        "",
    ])
if lm_geom_rows:
    lines.extend([
        f"### Real LM Emergent Geometric Compatibility (`{lm_preset}`)",
        "",
        "| Arch | `||A^T u||/||A||` | Rand Baseline | Alignment Gap | Diffeo Exact (%) | Goldilocks (%) | Jacobian `J` | Mean `|gamma|` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *lm_geom_rows,
        "",
    ])

report_path = out_root / "V7_ABC_REPORT.md"
report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(f"\n[DONE] Saved V7 A/B/C Report -> {report_path.resolve()}")
PYEOF

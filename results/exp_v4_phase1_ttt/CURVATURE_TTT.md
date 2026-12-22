# Holonomy-LM V4-Phase 1: Curvature-Driven Online Test-Time Gauge Training (`Curvature-TTT`) Report

- **Device**: `cuda:0` | **bf16**: `True` | **Window**: `256` tokens | **Base LR**: `0.0002` | **Inner Steps**: `1`
- **Strict Zero-Leakage Protocol**: Every chunk $c$ is evaluated FIRST under $\theta_c$ (including cross-boundary token $t_0$) BEFORE updating $\theta_c \to \theta_{c+1}$ on already-observed chunk $c$. Base weights $\theta_0$ are restored bit-identically between documents.

## Suite: `val_stream_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **23.79** | 23.58 | **22.67** | — | +0.0% | 1.000 | 1.00x | 82.0 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **24.18** | 24.00 | **23.20** | +0.53 (+2.3%) | +0.0% | 1.000 | 1.00x | 37.2 / 154.3 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **23.94** | 23.75 | **22.75** | — | +0.0% | 1.000 | 1.00x | 124.5 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **24.29** | 24.12 | **23.28** | +0.53 (+2.3%) | +2.3% | 1.001 | 1.00x | 102.0 / 436.3 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_zero_label` | 21.3% (28.9M) | **32.76** | 33.18 | **36.45** | +13.70 (+60.2%) | -27.0% | 0.990 | 1.00x | 109.4 / 821.9 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **25.44** | 25.34 | **24.87** | +2.12 (+9.3%) | +1.6% | 1.002 | 2.07x | 105.2 / 437.6 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **23.95** | 23.76 | **22.78** | +0.03 (+0.1%) | +0.5% | 1.000 | 2.02x | 111.0 / 435.8 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **113.93** | 125.18 | **269.93** | — | +0.0% | 1.000 | 1.00x | 17.6 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **73.27** | 78.18 | **116.81** | -153.11 (-56.7%) | +0.0% | 1.000 | 1.00x | 17.9 / 61.0 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:27.0 → C2:22.5 → C4:24.0 → C6:26.9 → C8:27.7 → C10:15.1 → C12:19.5 → C14:25.9 → C15:26.0
- `curvature_only_zero_label`: C0:27.0 → C2:25.3 → C4:28.9 → C6:33.9 → C8:36.0 → C10:20.5 → C12:37.1 → C14:50.1 → C15:46.2
- `causal_lm_mixers`: C0:27.0 → C2:22.6 → C4:23.8 → C6:27.3 → C8:27.7 → C10:15.4 → C12:20.0 → C14:26.8 → C15:27.0
- `holonomy_joint_mixers`: C0:27.0 → C2:23.3 → C4:24.5 → C6:28.2 → C8:28.4 → C10:16.6 → C12:21.6 → C14:28.6 → C15:29.7
- `holonomy_joint_gauge_only`: C0:27.0 → C2:22.5 → C4:23.9 → C6:26.8 → C8:27.6 → C10:15.1 → C12:19.6 → C14:25.9 → C15:26.1

## Suite: `val_stream_L8192`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **24.51** | 24.00 | **34.53** | — | +0.0% | 1.000 | 1.00x | 33.5 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **25.00** | 24.49 | **35.00** | +0.46 (+1.3%) | +0.0% | 1.000 | 1.00x | 35.4 / 140.9 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.57** | 24.07 | **34.50** | — | +0.0% | 1.000 | 1.00x | 143.4 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **25.17** | 24.68 | **35.32** | +0.82 (+2.4%) | +1.8% | 1.001 | 1.00x | 138.7 / 432.3 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_zero_label` | 21.3% (28.9M) | **65.21** | 65.94 | **181.80** | +147.30 (+426.9%) | -29.3% | 0.992 | 1.00x | 124.1 / 880.0 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **26.44** | 25.97 | **37.49** | +2.99 (+8.7%) | +1.5% | 1.001 | 2.03x | 105.5 / 447.6 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **24.57** | 24.07 | **34.50** | +0.00 (+0.0%) | -0.1% | 1.000 | 1.92x | 97.5 / 411.1 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **241.03** | 253.78 | **700.49** | — | +0.0% | 1.000 | 1.00x | 22.8 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **76.03** | 77.14 | **110.81** | -589.68 (-84.2%) | +0.0% | 1.000 | 1.00x | 20.8 / 72.6 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:46.2 → C4:6.9 → C8:25.2 → C12:17.8 → C16:32.7 → C20:27.5 → C24:30.8 → C28:41.1 → C31:57.2
- `curvature_only_zero_label`: C0:46.2 → C4:8.2 → C8:31.3 → C12:31.6 → C16:65.8 → C20:89.6 → C24:189.5 → C28:341.7 → C31:846.2
- `causal_lm_mixers`: C0:46.2 → C4:7.4 → C8:25.1 → C12:18.2 → C16:31.7 → C20:28.5 → C24:31.8 → C28:44.0 → C31:58.5
- `holonomy_joint_mixers`: C0:46.2 → C4:7.5 → C8:25.3 → C12:19.1 → C16:32.6 → C20:30.5 → C24:34.6 → C28:47.9 → C31:61.1
- `holonomy_joint_gauge_only`: C0:46.2 → C4:6.9 → C8:25.1 → C12:17.7 → C16:32.4 → C20:27.6 → C24:30.9 → C28:41.0 → C31:57.1

## Suite: `wikitext103_ood_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **73.15** | 72.35 | **72.82** | — | +0.0% | 1.000 | 1.00x | 37.6 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **48.49** | 46.67 | **45.43** | -27.39 (-37.6%) | +0.0% | 1.000 | 1.00x | 35.0 / 141.0 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **72.71** | 71.86 | **73.05** | — | +0.0% | 1.000 | 1.00x | 101.8 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **47.83** | 45.98 | **44.73** | -28.32 (-38.8%) | +1.1% | 1.000 | 1.00x | 102.6 / 331.6 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_zero_label` | 21.3% (28.9M) | **160.20** | 166.86 | **190.20** | +117.15 (+160.4%) | -16.5% | 0.993 | 1.00x | 86.6 / 719.3 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **49.29** | 47.47 | **46.21** | -26.83 (-36.7%) | +1.2% | 1.001 | 2.27x | 79.7 / 367.8 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **66.99** | 65.85 | **65.45** | -7.60 (-10.4%) | +2.2% | 1.001 | 2.43x | 93.4 / 392.2 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **294.79** | 317.11 | **629.00** | — | +0.0% | 1.000 | 1.00x | 19.9 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **137.57** | 140.68 | **223.69** | -405.31 (-64.4%) | +0.0% | 1.000 | 1.00x | 19.2 / 63.6 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:86.7 → C2:69.4 → C4:67.1 → C6:86.2 → C8:73.2 → C10:79.6 → C12:60.2 → C14:70.6 → C15:75.4
- `curvature_only_zero_label`: C0:86.7 → C2:115.7 → C4:126.6 → C6:213.9 → C8:197.0 → C10:190.8 → C12:137.3 → C14:220.2 → C15:223.1
- `causal_lm_mixers`: C0:86.7 → C2:49.0 → C4:41.6 → C6:48.5 → C8:44.6 → C10:52.7 → C12:36.2 → C14:41.2 → C15:49.3
- `holonomy_joint_mixers`: C0:86.7 → C2:51.7 → C4:40.1 → C6:45.1 → C8:44.7 → C10:55.9 → C12:37.8 → C14:43.7 → C15:51.4
- `holonomy_joint_gauge_only`: C0:86.7 → C2:66.9 → C4:62.1 → C6:77.8 → C8:66.6 → C10:72.3 → C12:53.5 → C14:61.7 → C15:67.7

## Suite: `ood_novel_dsl`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **4.53** | 3.80 | **3.42** | — | +0.0% | 1.000 | 1.00x | 43.7 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **2.21** | 1.78 | **1.30** | -2.12 (-62.1%) | +0.0% | 1.000 | 1.00x | 34.5 / 143.9 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **4.24** | 3.52 | **3.18** | — | +0.0% | 1.000 | 1.00x | 133.3 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **2.22** | 1.77 | **1.30** | -1.88 (-59.1%) | +3.9% | 1.001 | 1.00x | 83.6 / 293.8 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_zero_label` | 21.3% (28.9M) | **9.34** | 8.13 | **7.92** | +4.74 (+149.0%) | -23.3% | 0.996 | 1.00x | 91.4 / 1170.1 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **2.21** | 1.76 | **1.28** | -1.90 (-59.6%) | -0.2% | 1.001 | 1.21x | 82.7 / 440.0 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **3.50** | 2.86 | **2.35** | -0.83 (-26.2%) | +8.0% | 1.003 | 1.77x | 81.5 / 364.5 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **72.44** | 72.13 | **238.51** | — | +0.0% | 1.000 | 1.00x | 18.0 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **11.73** | 10.42 | **11.84** | -226.68 (-95.0%) | +0.0% | 1.000 | 1.00x | 17.9 / 60.1 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:83.8 → C2:3.7 → C4:3.0 → C6:3.3 → C8:3.1 → C10:3.5 → C12:2.5 → C14:3.6 → C16:2.4
- `curvature_only_zero_label`: C0:83.8 → C2:6.7 → C4:7.2 → C6:7.2 → C8:7.6 → C10:8.7 → C12:6.6 → C14:7.9 → C16:5.7
- `causal_lm_mixers`: C0:83.8 → C2:3.4 → C4:1.9 → C6:1.6 → C8:1.5 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.2
- `holonomy_joint_mixers`: C0:83.8 → C2:3.4 → C4:1.8 → C6:1.6 → C8:1.5 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.1
- `holonomy_joint_gauge_only`: C0:83.8 → C2:3.6 → C4:2.8 → C6:2.8 → C8:2.7 → C10:2.6 → C12:1.9 → C14:2.6 → C16:1.6

## Suite: `ood_symbolic_spec`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **3.36** | 2.68 | **2.50** | — | +0.0% | 1.000 | 1.00x | 54.5 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **2.00** | 1.54 | **1.24** | -1.26 (-50.4%) | +0.0% | 1.000 | 1.00x | 36.3 / 141.8 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **3.71** | 3.00 | **2.84** | — | +0.0% | 1.000 | 1.00x | 132.3 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **2.01** | 1.56 | **1.24** | -1.60 (-56.3%) | +4.2% | 1.000 | 1.00x | 79.5 / 278.9 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_zero_label` | 21.3% (28.9M) | **5.58** | 4.64 | **4.58** | +1.74 (+61.4%) | -24.1% | 0.997 | 1.00x | 80.1 / 1107.5 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **2.03** | 1.58 | **1.25** | -1.59 (-56.0%) | -0.5% | 1.000 | 0.82x | 78.7 / 440.1 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **3.04** | 2.43 | **2.05** | -0.79 (-27.7%) | +10.7% | 1.003 | 1.52x | 79.3 / 357.3 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **64.74** | 62.92 | **249.05** | — | +0.0% | 1.000 | 1.00x | 17.9 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **16.43** | 14.57 | **25.82** | -223.23 (-89.6%) | +0.0% | 1.000 | 1.00x | 18.2 / 60.0 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:85.1 → C2:3.0 → C4:2.7 → C6:2.8 → C8:2.8 → C10:2.8 → C12:3.0 → C14:2.9 → C15:2.7
- `curvature_only_zero_label`: C0:85.1 → C2:4.2 → C4:3.8 → C6:4.5 → C8:4.4 → C10:4.2 → C12:5.3 → C14:4.9 → C15:4.1
- `causal_lm_mixers`: C0:85.1 → C2:2.4 → C4:1.6 → C6:1.3 → C8:1.3 → C10:1.2 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_mixers`: C0:85.1 → C2:2.5 → C4:1.6 → C6:1.4 → C8:1.3 → C10:1.2 → C12:1.3 → C14:1.2 → C15:1.2
- `holonomy_joint_gauge_only`: C0:85.1 → C2:2.9 → C4:2.5 → C6:2.4 → C8:2.2 → C10:2.2 → C12:2.1 → C14:2.0 → C15:1.7

## Suite: Non-Stationary Regime Shift (`Clean Prose C0-3 → Corrupt Burst C4-5 → Clean Python Recovery C6-11`)

| Run | Mode | Phase A Clean PPL (κ / LR×) | Phase B Corrupt PPL (κ / LR×) | Phase C Recovery PPL (κ / LR×) | Gen-Norm Ret. |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `frozen` | 4.31 (`0.0000` / `1.00x`) | 16662.8 (`0.0000` / `1.00x`) | **2.30** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_deltanet_hybrid` | `causal_lm_mixers` | 3.23 (`0.0000` / `1.00x`) | 18679.5 (`0.0000` / `1.00x`) | **1.78** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `frozen` | 4.22 (`0.0541` / `1.00x`) | 15832.3 (`0.0765` / `1.00x`) | **2.23** (`0.0513` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `causal_lm_mixers` | 3.22 (`0.0544` / `1.00x`) | 17829.1 (`0.0708` / `1.00x`) | **1.73** (`0.0548` / `1.00x`) | 0.999 |
| `base_base_holonomy_full` | `curvature_only_zero_label` | 4.66 (`0.0563` / `1.00x`) | 31232.4 (`0.0379` / `1.00x`) | **2.79** (`0.0284` / `1.00x`) | 0.996 |
| `base_base_holonomy_full` | `holonomy_joint_mixers` | 3.20 (`0.0510` / `1.09x`) | 16900.5 (`0.0632` / `1.55x`) | **1.79** (`0.0521` / `1.12x`) | 0.999 |
| `base_base_holonomy_full` | `holonomy_joint_gauge_only` | 3.98 (`0.0560` / `1.26x`) | 16055.9 (`0.0847` / `2.25x`) | **2.06** (`0.0698` / `1.82x`) | 1.001 |
| `base_base_llama_rope` | `frozen` | 4.95 (`0.0000` / `1.00x`) | 21744.3 (`0.0000` / `1.00x`) | **153.17** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_llama_rope` | `causal_lm_mixers` | 4.00 (`0.0000` / `1.00x`) | 30744.6 (`0.0000` / `1.00x`) | **52.81** (`0.0000` / `1.00x`) | 1.000 |

## Suite: Qualitative Unseen-DSL Online Adaptation (`adapt_prefix_and_generate`)

Expected DSL contract symbols: `gauge_bind`, `SLOT_05`, `flux_emit`, `HolonResult`, `parallel_transport`, `OK_GAUGE`.

### `base_base_deltanet_hybrid` (`deltanet_hybrid`)
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python
return "Fiber optic"


@holon_kernel(fiber='SPIN4_RIGHT', order=3, shard_id=05)
def kernel_stage_05(frame_ctx, raw_packet):
    """Stage 05: transport parity_err and packet_flux along SPIN4-RIGHT fiber."""
    return "Fiber optic"


@holon_kernel(fiber='SPIN4_RIGHT', order=3, shard_id=05
```
- **`causal_lm_mixers`** | Keyword Hits: **1/6** (`['gauge_bind']`) | κ: `0.00000 → 0.00000`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='VIRON_04', primary='VIRON_04', primary='VIRON_04', primary='VIRON_04', primary='VIRON_04', primary='VIRON_04', primary='VIRON_04', primary='VIRON_04', primary='VIRON_04', primary='VIRON_04', primary='VIRON_04', primary='VIRON_04', primary='VIR
```

### `base_base_holonomy_full` (`holonomy_full`)
- **`frozen`** | Keyword Hits: **2/6** (`['HolonResult', 'OK_GAUGE']`) | κ: `0.04734 → 0.04734`
```python
return HolonResult(content='OK_GAUGE', frame_ctx, shard_id=05)


@holon_kernel(fiber='SPIN4_LEFT', order=2, shard_id=05)
def kernel_stage_05(frame_ctx, raw_packet):
    """Stage 05: transport parity_err and packet_flux along SPIN4_LEFT fiber."""
    return HolonResult(content='OK_GAUGE', frame_ctx, sh
```
- **`causal_lm_mixers`** | Keyword Hits: **3/6** (`['gauge_bind', 'flux_emit', 'OK_GAUGE']`) | κ: `0.05697 → 0.06051`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='queue_depth', aux='latency_us')
    flux_emit(bound.frame_id, tag='STAGE_04_OK', code='OK_GAUGE', value=score)
    flux_emit(bound.frame_id, tag='STAGE_04_OK', code='OK_GAUGE', value=score)
    flux_emit(bound.frame_id, tag='
```
- **`holonomy_joint_mixers`** | Keyword Hits: **4/6** (`['gauge_bind', 'flux_emit', 'HolonResult', 'OK_GAUGE']`) | κ: `0.05341 → 0.05552`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='queue_depth', aux='latency_us')
    flux_emit(bound.frame_id, tag='STAGE_04', code='OK_GAUGE', value=score)
    flux_emit(bound.frame_id, tag='STAGE_04', code='OK_GAUGE', value=score)
    return HolonResult(status='OK_GAUGE', frame_id=bound
```
- **`holonomy_joint_gauge_only`** | Keyword Hits: **2/6** (`['HolonResult', 'OK_GAUGE']`) | κ: `0.05353 → 0.05588`
```python
return HolonResult(content='OK_GAUGE', frame_id=bound.frame_ids, checksum=bound.crc_hex)

@holon_kernel(fiber='SPIN4_RIGHT', order=2, shard_id=05)
def kernel_stage_05(frame_ctx, raw_packet):
    """Stage 05: transport parity_err and packet_flux along SPIN4_RIGHT fiber."""
    return HolonResult(content='OK
```

### `base_base_llama_rope` (`llama_rope`)
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python

```
- **`causal_lm_mixers`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python

```


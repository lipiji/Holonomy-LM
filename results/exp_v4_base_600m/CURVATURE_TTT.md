# Holonomy-LM V4-Phase 1: Curvature-Driven Online Test-Time Gauge Training (`Curvature-TTT`) Report

- **Device**: `cuda:0` | **bf16**: `True` | **Window**: `256` tokens | **Base LR**: `0.0002` | **Inner Steps**: `1`
- **Strict Zero-Leakage Protocol**: Every chunk $c$ is evaluated FIRST under $\theta_c$ (including cross-boundary token $t_0$) BEFORE updating $\theta_c \to \theta_{c+1}$ on already-observed chunk $c$. Base weights $\theta_0$ are restored bit-identically between documents.

## Suite: `val_stream_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **23.79** | 23.58 | **22.67** | — | +0.0% | 1.000 | 1.00x | 68.9 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **24.18** | 24.00 | **23.19** | +0.52 (+2.3%) | +0.0% | 1.000 | 1.00x | 35.6 / 141.3 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **23.98** | 23.79 | **22.98** | — | +0.0% | 1.000 | 1.00x | 150.0 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **24.38** | 24.20 | **23.59** | +0.61 (+2.7%) | +3.0% | 1.000 | 1.00x | 149.7 / 461.3 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **24.00** | 23.80 | **22.98** | +0.01 (+0.0%) | -21.1% | 1.001 | 1.00x | 150.2 / 938.4 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **24.26** | 24.08 | **23.44** | +0.46 (+2.0%) | -2.4% | 1.000 | 0.85x | 142.9 / 574.1 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **23.98** | 23.79 | **22.98** | +0.00 (+0.0%) | -2.8% | 1.000 | 0.87x | 148.9 / 577.2 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **113.93** | 125.18 | **269.93** | — | +0.0% | 1.000 | 1.00x | 20.6 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **73.29** | 78.20 | **116.85** | -153.07 (-56.7%) | +0.0% | 1.000 | 1.00x | 20.4 / 67.8 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:27.2 → C2:22.1 → C4:24.0 → C6:26.1 → C8:27.6 → C10:15.0 → C12:19.9 → C14:25.8 → C15:26.5
- `curvature_only_connection`: C0:27.2 → C2:22.1 → C4:24.0 → C6:26.2 → C8:27.6 → C10:15.0 → C12:19.9 → C14:25.8 → C15:26.4
- `causal_lm_mixers`: C0:27.2 → C2:21.9 → C4:23.7 → C6:26.6 → C8:28.1 → C10:15.4 → C12:20.4 → C14:26.9 → C15:27.2
- `holonomy_joint_mixers`: C0:27.2 → C2:21.9 → C4:23.5 → C6:26.5 → C8:27.9 → C10:15.3 → C12:20.2 → C14:26.8 → C15:27.0
- `holonomy_joint_gauge_only`: C0:27.2 → C2:22.0 → C4:24.0 → C6:26.1 → C8:27.6 → C10:15.0 → C12:19.9 → C14:25.8 → C15:26.5

## Suite: `val_stream_L8192`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **24.51** | 24.00 | **34.53** | — | +0.0% | 1.000 | 1.00x | 37.1 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **25.00** | 24.50 | **35.01** | +0.47 (+1.4%) | +0.0% | 1.000 | 1.00x | 42.7 / 162.8 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.57** | 24.04 | **34.36** | — | +0.0% | 1.000 | 1.00x | 148.1 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **25.04** | 24.51 | **34.83** | +0.47 (+1.4%) | +1.8% | 1.000 | 1.00x | 149.8 / 464.4 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **24.59** | 24.06 | **34.39** | +0.03 (+0.1%) | -19.9% | 1.001 | 1.00x | 143.6 / 922.1 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **24.85** | 24.32 | **34.53** | +0.17 (+0.5%) | -2.0% | 1.000 | 0.80x | 139.1 / 555.2 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **24.56** | 24.03 | **34.33** | -0.03 (-0.1%) | -2.2% | 1.000 | 0.78x | 106.9 / 488.4 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **241.03** | 253.78 | **700.49** | — | +0.0% | 1.000 | 1.00x | 22.0 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **76.05** | 77.16 | **110.82** | -589.67 (-84.2%) | +0.0% | 1.000 | 1.00x | 21.6 / 74.5 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:48.6 → C4:6.7 → C8:25.5 → C12:18.2 → C16:30.9 → C20:27.6 → C24:30.4 → C28:41.7 → C31:56.6
- `curvature_only_connection`: C0:48.6 → C4:6.7 → C8:25.6 → C12:18.2 → C16:30.9 → C20:27.6 → C24:30.5 → C28:41.9 → C31:56.6
- `causal_lm_mixers`: C0:48.6 → C4:7.2 → C8:25.3 → C12:18.6 → C16:30.1 → C20:29.1 → C24:30.9 → C28:43.8 → C31:57.3
- `holonomy_joint_mixers`: C0:48.6 → C4:6.9 → C8:25.3 → C12:18.6 → C16:30.1 → C20:28.7 → C24:30.7 → C28:43.0 → C31:56.8
- `holonomy_joint_gauge_only`: C0:48.6 → C4:6.7 → C8:25.5 → C12:18.2 → C16:30.9 → C20:27.6 → C24:30.5 → C28:41.6 → C31:56.4

## Suite: `wikitext103_ood_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **73.15** | 72.35 | **72.82** | — | +0.0% | 1.000 | 1.00x | 37.1 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **48.34** | 46.51 | **45.13** | -27.68 (-38.0%) | +0.0% | 1.000 | 1.00x | 37.8 / 149.1 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **70.64** | 69.56 | **69.47** | — | +0.0% | 1.000 | 1.00x | 101.8 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **46.84** | 44.88 | **43.45** | -26.02 (-37.5%) | +2.3% | 1.000 | 1.00x | 109.1 / 368.1 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **70.57** | 69.49 | **69.36** | -0.11 (-0.2%) | -19.9% | 1.001 | 1.00x | 111.2 / 839.7 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **47.12** | 45.17 | **43.94** | -25.53 (-36.8%) | -4.2% | 1.000 | 0.80x | 111.9 / 504.4 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **67.03** | 65.78 | **64.47** | -5.00 (-7.2%) | -3.0% | 1.000 | 1.06x | 113.1 / 494.7 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **294.79** | 317.11 | **629.00** | — | +0.0% | 1.000 | 1.00x | 19.5 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **137.59** | 140.71 | **223.68** | -405.32 (-64.4%) | +0.0% | 1.000 | 1.00x | 19.7 / 65.6 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:89.0 → C2:72.0 → C4:65.3 → C6:84.1 → C8:66.1 → C10:80.3 → C12:57.0 → C14:69.0 → C15:72.1
- `curvature_only_connection`: C0:89.0 → C2:72.0 → C4:65.2 → C6:83.9 → C8:66.1 → C10:80.2 → C12:57.0 → C14:68.8 → C15:71.7
- `causal_lm_mixers`: C0:89.0 → C2:49.6 → C4:41.0 → C6:46.0 → C8:43.0 → C10:54.7 → C12:34.0 → C14:40.6 → C15:48.0
- `holonomy_joint_mixers`: C0:89.0 → C2:49.2 → C4:40.6 → C6:46.6 → C8:43.2 → C10:54.9 → C12:33.8 → C14:41.2 → C15:48.3
- `holonomy_joint_gauge_only`: C0:89.0 → C2:70.3 → C4:62.7 → C6:79.7 → C8:62.7 → C10:75.3 → C12:52.6 → C14:61.7 → C15:66.1

## Suite: `ood_novel_dsl`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **4.53** | 3.80 | **3.42** | — | +0.0% | 1.000 | 1.00x | 37.3 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **2.21** | 1.78 | **1.30** | -2.12 (-62.1%) | +0.0% | 1.000 | 1.00x | 38.6 / 149.2 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **4.58** | 3.83 | **3.45** | — | +0.0% | 1.000 | 1.00x | 111.3 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **2.19** | 1.75 | **1.27** | -2.18 (-63.1%) | +3.6% | 1.001 | 1.00x | 113.8 / 377.2 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **4.59** | 3.84 | **3.45** | -0.00 (-0.1%) | -22.5% | 1.001 | 1.00x | 112.1 / 836.9 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **2.22** | 1.77 | **1.29** | -2.17 (-62.7%) | -4.4% | 1.001 | 1.09x | 111.3 / 502.4 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **3.77** | 3.12 | **2.55** | -0.90 (-26.2%) | +3.4% | 1.002 | 1.22x | 109.4 / 486.3 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **72.44** | 72.13 | **238.51** | — | +0.0% | 1.000 | 1.00x | 19.9 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **11.72** | 10.41 | **11.82** | -226.69 (-95.0%) | +0.0% | 1.000 | 1.00x | 20.1 / 66.3 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:79.7 → C2:4.8 → C4:3.5 → C6:3.6 → C8:3.5 → C10:3.9 → C12:2.9 → C14:3.8 → C16:2.5
- `curvature_only_connection`: C0:79.7 → C2:4.8 → C4:3.5 → C6:3.7 → C8:3.5 → C10:4.0 → C12:2.8 → C14:3.7 → C16:2.4
- `causal_lm_mixers`: C0:79.7 → C2:3.8 → C4:1.9 → C6:1.5 → C8:1.4 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.1
- `holonomy_joint_mixers`: C0:79.7 → C2:3.8 → C4:1.9 → C6:1.6 → C8:1.5 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.1
- `holonomy_joint_gauge_only`: C0:79.7 → C2:4.7 → C4:3.2 → C6:3.1 → C8:2.9 → C10:2.9 → C12:2.2 → C14:2.6 → C16:1.8

## Suite: `ood_symbolic_spec`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **3.36** | 2.68 | **2.50** | — | +0.0% | 1.000 | 1.00x | 41.5 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **1.99** | 1.53 | **1.23** | -1.27 (-50.8%) | +0.0% | 1.000 | 1.00x | 37.2 / 140.4 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **3.36** | 2.69 | **2.52** | — | +0.0% | 1.000 | 1.00x | 108.4 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **1.97** | 1.52 | **1.23** | -1.29 (-51.3%) | +3.8% | 1.000 | 1.00x | 110.0 / 367.2 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **3.44** | 2.76 | **2.61** | +0.09 (+3.6%) | -25.3% | 1.001 | 1.00x | 111.2 / 853.0 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **1.98** | 1.53 | **1.25** | -1.27 (-50.3%) | -6.0% | 1.000 | 1.27x | 114.7 / 562.5 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **2.86** | 2.27 | **2.00** | -0.52 (-20.7%) | +3.1% | 1.002 | 1.33x | 113.8 / 497.1 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **64.74** | 62.92 | **249.05** | — | +0.0% | 1.000 | 1.00x | 19.8 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **16.40** | 14.54 | **25.76** | -223.29 (-89.7%) | +0.0% | 1.000 | 1.00x | 20.5 / 68.7 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:92.3 → C2:2.7 → C4:2.5 → C6:2.5 → C8:2.5 → C10:2.5 → C12:2.8 → C14:2.6 → C15:2.3
- `curvature_only_connection`: C0:92.3 → C2:2.7 → C4:2.5 → C6:2.5 → C8:2.6 → C10:2.6 → C12:2.9 → C14:2.7 → C15:2.4
- `causal_lm_mixers`: C0:92.3 → C2:2.2 → C4:1.6 → C6:1.4 → C8:1.3 → C10:1.3 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_mixers`: C0:92.3 → C2:2.1 → C4:1.6 → C6:1.4 → C8:1.3 → C10:1.3 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_gauge_only`: C0:92.3 → C2:2.6 → C4:2.2 → C6:2.1 → C8:2.0 → C10:2.0 → C12:2.2 → C14:2.0 → C15:1.7

## Suite: Non-Stationary Regime Shift (`Clean Prose C0-3 → Corrupt Burst C4-5 → Clean Python Recovery C6-11`)

| Run | Mode | Phase A Clean PPL (κ / LR×) | Phase B Corrupt PPL (κ / LR× / Shield) | C6 Immediate Recovery | Phase C Mean PPL (κ / LR×) | Gen-Norm Ret. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `frozen` | 4.31 (`0.0000` / `1.00x`) | 16662.8 (`0.0000` / `1.00x` / `0/2`) | **11.66** | **2.30** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_deltanet_hybrid` | `causal_lm_mixers` | 3.23 (`0.0000` / `1.00x`) | 18647.9 (`0.0000` / `1.00x` / `0/2`) | **12.90** | **1.78** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `frozen` | 4.51 (`0.1161` / `1.00x`) | 16664.7 (`0.1588` / `1.00x` / `0/2`) | **11.01** | **2.25** (`0.1001` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `causal_lm_mixers` | 3.23 (`0.1332` / `1.00x`) | 19068.3 (`0.1773` / `1.00x` / `0/2`) | **12.78** | **1.75** (`0.1366` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `curvature_only_connection` | 4.48 (`0.0727` / `1.00x`) | 16715.0 (`0.1176` / `1.00x` / `0/2`) | **10.99** | **2.23** (`0.0825` / `1.00x`) | 1.001 |
| `base_base_holonomy_full` | `holonomy_joint_mixers` | 3.27 (`0.1098` / `0.95x`) | 28248.8 (`0.1542` / `0.00x` / `2/2`) | **11.97** | **1.69** (`0.1111` / `0.81x`) | 0.999 |
| `base_base_holonomy_full` | `holonomy_joint_gauge_only` | 4.28 (`0.1074` / `0.90x`) | 17825.9 (`0.1626` / `0.00x` / `2/2`) | **11.01** | **2.11** (`0.1159` / `1.06x`) | 1.001 |
| `base_base_llama_rope` | `frozen` | 4.95 (`0.0000` / `1.00x`) | 21744.3 (`0.0000` / `1.00x` / `0/2`) | **227.49** | **153.17** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_llama_rope` | `causal_lm_mixers` | 4.00 (`0.0000` / `1.00x`) | 30740.0 (`0.0000` / `1.00x` / `0/2`) | **551.92** | **52.74** (`0.0000` / `1.00x`) | 1.000 |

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
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.11449 → 0.11449`
```python
if raw_packet is None:
        return 0
    else:
        return 1
    
@holon_kernel(fiber='SPIN4_RIGHT', order=3, shard_id=05)
def kernel_stage_05(frame_ctx, raw_packet):
    """Stage 05: transport parity_err and packet_flux along SPIN4_RIGHT fiber."""
    if raw
```
- **`causal_lm_mixers`** | Keyword Hits: **4/6** (`['gauge_bind', 'flux_emit', 'HolonResult', 'OK_GAUGE']`) | κ: `0.13380 → 0.14172`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='queue_depth', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='STAGE_04_OK', code='OK_GAUGE', value=score)
        return HolonResult(status='OK_GAUGE', frame_id=bound.frame_id, checksum=
```
- **`holonomy_joint_mixers`** | Keyword Hits: **4/6** (`['gauge_bind', 'flux_emit', 'HolonResult', 'OK_GAUGE']`) | κ: `0.11182 → 0.10759`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='queue_depth', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='STAGE_04_OK', code='OK_GAUGE', value=score)
        return HolonResult(status='OK_GAUGE', frame_id=bound.frame_id, checksum=
```
- **`holonomy_joint_gauge_only`** | Keyword Hits: **0/6** (`[]`) | κ: `0.11186 → 0.11091`
```python
if raw_packet is None:
        return 0
    else:
        return 1
    
@holon_kernel(fiber='SPIN4_RIGHT', order=3, shard_id=05)
def kernel_stage_05(frame_ctx, raw_packet):
    """Stage 05: transport parity_err and packet_flux along SPIN4_RIGHT fiber."""
    if raw
```

### `base_base_llama_rope` (`llama_rope`)
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python

```
- **`causal_lm_mixers`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python

```


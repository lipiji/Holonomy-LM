# Holonomy-LM V4-Phase 1: Curvature-Driven Online Test-Time Gauge Training (`Curvature-TTT`) Report

- **Device**: `cuda:0` | **bf16**: `True` | **Window**: `256` tokens | **Base LR**: `0.0002` | **Inner Steps**: `1`
- **Strict Zero-Leakage Protocol**: Every chunk $c$ is evaluated FIRST under $\theta_c$ (including cross-boundary token $t_0$) BEFORE updating $\theta_c \to \theta_{c+1}$ on already-observed chunk $c$. Base weights $\theta_0$ are restored bit-identically between documents.

## Suite: `val_stream_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **23.79** | 23.58 | **22.67** | — | +0.0% | 1.000 | 1.00x | 60.9 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **24.18** | 24.00 | **23.19** | +0.52 (+2.3%) | +0.0% | 1.000 | 1.00x | 26.2 / 120.4 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **23.94** | 23.75 | **22.78** | — | +0.0% | 1.000 | 1.00x | 165.1 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **24.39** | 24.22 | **23.40** | +0.62 (+2.7%) | +4.0% | 1.000 | 1.00x | 192.2 / 554.3 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **23.96** | 23.76 | **22.79** | +0.01 (+0.0%) | -20.5% | 1.002 | 1.00x | 164.0 / 1056.0 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **24.23** | 24.05 | **23.23** | +0.45 (+2.0%) | -1.3% | 1.000 | 0.84x | 148.7 / 613.9 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **23.94** | 23.75 | **22.79** | +0.01 (+0.0%) | -2.1% | 1.000 | 0.86x | 164.0 / 637.4 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **113.93** | 125.18 | **269.93** | — | +0.0% | 1.000 | 1.00x | 18.4 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **73.27** | 78.18 | **116.81** | -153.12 (-56.7%) | +0.0% | 1.000 | 1.00x | 18.5 / 63.2 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:27.1 → C2:22.2 → C4:24.2 → C6:27.3 → C8:27.3 → C10:15.1 → C12:19.4 → C14:25.5 → C15:26.5
- `curvature_only_connection`: C0:27.1 → C2:22.3 → C4:24.2 → C6:27.3 → C8:27.3 → C10:15.1 → C12:19.4 → C14:25.5 → C15:26.5
- `causal_lm_mixers`: C0:27.1 → C2:22.1 → C4:24.1 → C6:28.4 → C8:28.0 → C10:15.6 → C12:19.9 → C14:26.7 → C15:27.3
- `holonomy_joint_mixers`: C0:27.1 → C2:22.0 → C4:23.9 → C6:28.0 → C8:27.8 → C10:15.4 → C12:19.7 → C14:26.5 → C15:27.2
- `holonomy_joint_gauge_only`: C0:27.1 → C2:22.2 → C4:24.1 → C6:27.4 → C8:27.3 → C10:15.1 → C12:19.4 → C14:25.6 → C15:26.5

## Suite: `val_stream_L8192`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **24.51** | 24.00 | **34.53** | — | +0.0% | 1.000 | 1.00x | 25.5 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **25.00** | 24.50 | **35.00** | +0.47 (+1.4%) | +0.0% | 1.000 | 1.00x | 25.9 / 119.8 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.55** | 23.97 | **34.34** | — | +0.0% | 1.000 | 1.00x | 146.8 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **25.15** | 24.58 | **34.96** | +0.62 (+1.8%) | +2.7% | 1.000 | 1.00x | 163.6 / 496.3 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **24.57** | 24.00 | **34.38** | +0.04 (+0.1%) | -18.9% | 1.002 | 1.00x | 156.1 / 1028.6 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **25.13** | 24.56 | **34.67** | +0.33 (+1.0%) | -1.1% | 1.000 | 0.83x | 162.1 / 663.8 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **24.55** | 23.97 | **34.35** | +0.01 (+0.0%) | -1.7% | 1.000 | 0.83x | 161.4 / 648.8 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **241.03** | 253.78 | **700.49** | — | +0.0% | 1.000 | 1.00x | 20.4 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **76.07** | 77.18 | **110.85** | -589.64 (-84.2%) | +0.0% | 1.000 | 1.00x | 20.3 / 70.9 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:51.4 → C4:6.8 → C8:24.8 → C12:17.8 → C16:33.0 → C20:28.7 → C24:27.8 → C28:40.0 → C31:55.6
- `curvature_only_connection`: C0:51.4 → C4:6.8 → C8:24.8 → C12:17.9 → C16:33.0 → C20:28.6 → C24:27.9 → C28:40.3 → C31:55.6
- `causal_lm_mixers`: C0:51.4 → C4:7.6 → C8:24.9 → C12:18.2 → C16:32.2 → C20:29.7 → C24:29.1 → C28:41.8 → C31:57.0
- `holonomy_joint_mixers`: C0:51.4 → C4:8.0 → C8:25.0 → C12:18.2 → C16:32.2 → C20:29.6 → C24:28.7 → C28:41.2 → C31:56.8
- `holonomy_joint_gauge_only`: C0:51.4 → C4:6.8 → C8:24.8 → C12:17.8 → C16:33.0 → C20:28.7 → C24:28.0 → C28:40.0 → C31:55.8

## Suite: `wikitext103_ood_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **73.15** | 72.35 | **72.82** | — | +0.0% | 1.000 | 1.00x | 25.5 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **48.32** | 46.49 | **45.10** | -27.72 (-38.1%) | +0.0% | 1.000 | 1.00x | 25.7 / 115.0 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **72.69** | 71.64 | **72.73** | — | +0.0% | 1.000 | 1.00x | 159.8 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **47.39** | 45.40 | **44.49** | -28.24 (-38.8%) | +2.6% | 1.000 | 1.00x | 161.9 / 487.0 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **72.73** | 71.68 | **72.81** | +0.08 (+0.1%) | -18.6% | 1.002 | 1.00x | 144.8 / 1063.8 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **47.42** | 45.43 | **44.68** | -28.05 (-38.6%) | -3.2% | 1.000 | 0.96x | 132.4 / 612.0 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **65.04** | 63.63 | **62.49** | -10.24 (-14.1%) | -1.6% | 1.000 | 1.25x | 125.3 / 569.2 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **294.79** | 317.11 | **629.00** | — | +0.0% | 1.000 | 1.00x | 18.8 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **137.60** | 140.71 | **223.71** | -405.29 (-64.4%) | +0.0% | 1.000 | 1.00x | 19.0 / 62.8 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:90.4 → C2:68.7 → C4:65.5 → C6:88.1 → C8:70.9 → C10:83.0 → C12:60.6 → C14:74.9 → C15:71.5
- `curvature_only_connection`: C0:90.4 → C2:68.8 → C4:65.4 → C6:87.8 → C8:71.0 → C10:83.2 → C12:60.5 → C14:74.8 → C15:72.6
- `causal_lm_mixers`: C0:90.4 → C2:46.7 → C4:41.4 → C6:48.2 → C8:44.4 → C10:53.5 → C12:34.9 → C14:43.8 → C15:48.0
- `holonomy_joint_mixers`: C0:90.4 → C2:46.3 → C4:41.1 → C6:48.4 → C8:45.2 → C10:53.7 → C12:35.1 → C14:43.6 → C15:48.2
- `holonomy_joint_gauge_only`: C0:90.4 → C2:64.9 → C4:59.8 → C6:76.9 → C8:61.7 → C10:72.4 → C12:50.9 → C14:63.1 → C15:63.0

## Suite: `ood_novel_dsl`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **4.53** | 3.80 | **3.42** | — | +0.0% | 1.000 | 1.00x | 26.7 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **2.21** | 1.78 | **1.30** | -2.12 (-62.1%) | +0.0% | 1.000 | 1.00x | 26.0 / 115.8 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **4.67** | 3.93 | **3.52** | — | +0.0% | 1.000 | 1.00x | 123.9 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **2.23** | 1.78 | **1.28** | -2.24 (-63.6%) | +3.6% | 1.000 | 1.00x | 122.7 / 408.1 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **5.19** | 4.39 | **4.01** | +0.49 (+13.9%) | -20.3% | 1.001 | 1.00x | 124.0 / 973.6 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **2.20** | 1.76 | **1.26** | -2.26 (-64.3%) | -3.1% | 1.000 | 1.18x | 122.8 / 564.2 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **3.45** | 2.85 | **2.20** | -1.32 (-37.5%) | +2.1% | 1.001 | 1.34x | 124.1 / 560.5 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **72.44** | 72.13 | **238.51** | — | +0.0% | 1.000 | 1.00x | 18.6 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **11.72** | 10.41 | **11.82** | -226.69 (-95.0%) | +0.0% | 1.000 | 1.00x | 18.7 / 62.5 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:74.7 → C2:4.6 → C4:3.5 → C6:3.8 → C8:3.6 → C10:3.8 → C12:2.9 → C14:4.0 → C16:2.7
- `curvature_only_connection`: C0:74.7 → C2:4.9 → C4:3.9 → C6:4.4 → C8:4.1 → C10:4.3 → C12:3.3 → C14:4.6 → C16:3.0
- `causal_lm_mixers`: C0:74.7 → C2:3.7 → C4:1.9 → C6:1.6 → C8:1.4 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.1
- `holonomy_joint_mixers`: C0:74.7 → C2:3.8 → C4:1.9 → C6:1.6 → C8:1.4 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.1
- `holonomy_joint_gauge_only`: C0:74.7 → C2:4.5 → C4:3.1 → C6:2.9 → C8:2.5 → C10:2.5 → C12:1.8 → C14:2.4 → C16:1.5

## Suite: `ood_symbolic_spec`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **3.36** | 2.68 | **2.50** | — | +0.0% | 1.000 | 1.00x | 29.4 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **2.00** | 1.54 | **1.24** | -1.26 (-50.6%) | +0.0% | 1.000 | 1.00x | 25.9 / 114.1 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **3.33** | 2.69 | **2.53** | — | +0.0% | 1.000 | 1.00x | 126.2 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **2.00** | 1.55 | **1.24** | -1.28 (-50.8%) | +4.2% | 0.998 | 1.00x | 122.3 / 401.9 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **3.60** | 2.92 | **2.78** | +0.25 (+10.0%) | -22.2% | 1.001 | 1.00x | 125.2 / 973.5 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **1.99** | 1.55 | **1.23** | -1.30 (-51.4%) | -3.1% | 0.998 | 1.33x | 122.6 / 563.0 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **2.61** | 2.07 | **1.75** | -0.78 (-30.8%) | +2.3% | 1.000 | 1.47x | 123.9 / 551.9 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **64.74** | 62.92 | **249.05** | — | +0.0% | 1.000 | 1.00x | 18.3 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **16.40** | 14.54 | **25.75** | -223.30 (-89.7%) | +0.0% | 1.000 | 1.00x | 18.7 / 61.3 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:83.3 → C2:2.7 → C4:2.4 → C6:2.4 → C8:2.4 → C10:2.6 → C12:2.7 → C14:2.6 → C15:2.3
- `curvature_only_connection`: C0:83.3 → C2:2.9 → C4:2.6 → C6:2.6 → C8:2.6 → C10:2.8 → C12:3.0 → C14:2.9 → C15:2.6
- `causal_lm_mixers`: C0:83.3 → C2:2.2 → C4:1.5 → C6:1.4 → C8:1.3 → C10:1.3 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_mixers`: C0:83.3 → C2:2.1 → C4:1.5 → C6:1.4 → C8:1.3 → C10:1.2 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_gauge_only`: C0:83.3 → C2:2.6 → C4:2.1 → C6:1.9 → C8:1.8 → C10:1.8 → C12:1.9 → C14:1.7 → C15:1.5

## Suite: Non-Stationary Regime Shift (`Clean Prose C0-3 → Corrupt Burst C4-5 → Clean Python Recovery C6-11`)

| Run | Mode | Phase A Clean PPL (κ / LR×) | Phase B Corrupt PPL (κ / LR× / Shield) | C6 Immediate Recovery | Phase C Mean PPL (κ / LR×) | Gen-Norm Ret. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `frozen` | 4.31 (`0.0000` / `1.00x`) | 16662.8 (`0.0000` / `1.00x` / `0/2`) | **11.66** | **2.30** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_deltanet_hybrid` | `causal_lm_mixers` | 3.23 (`0.0000` / `1.00x`) | 18686.0 (`0.0000` / `1.00x` / `0/2`) | **12.93** | **1.78** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `frozen` | 4.21 (`0.0844` / `1.00x`) | 17653.3 (`0.1113` / `1.00x` / `0/2`) | **10.89** | **2.26** (`0.0855` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `causal_lm_mixers` | 3.30 (`0.1002` / `1.00x`) | 16390.4 (`0.1469` / `1.00x` / `0/2`) | **12.87** | **1.77** (`0.1216` / `1.00x`) | 0.999 |
| `base_base_holonomy_full` | `curvature_only_connection` | 4.32 (`0.0537` / `1.00x`) | 17133.2 (`0.0787` / `1.00x` / `0/2`) | **10.81** | **2.27** (`0.0652` / `1.00x`) | 1.001 |
| `base_base_holonomy_full` | `holonomy_joint_mixers` | 3.33 (`0.0825` / `0.93x`) | 21640.9 (`0.1064` / `0.00x` / `2/2`) | **11.44** | **1.71** (`0.0896` / `1.43x`) | 0.999 |
| `base_base_holonomy_full` | `holonomy_joint_gauge_only` | 4.06 (`0.0787` / `0.70x`) | 18260.4 (`0.1121` / `0.00x` / `2/2`) | **10.94** | **2.01** (`0.0998` / `1.46x`) | 1.001 |
| `base_base_llama_rope` | `frozen` | 4.95 (`0.0000` / `1.00x`) | 21744.3 (`0.0000` / `1.00x` / `0/2`) | **227.49** | **153.17** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_llama_rope` | `causal_lm_mixers` | 4.00 (`0.0000` / `1.00x`) | 30786.0 (`0.0000` / `1.00x` / `0/2`) | **549.78** | **52.64** (`0.0000` / `1.00x`) | 1.000 |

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
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.09935 → 0.09935`
```python
return raw_packet

if __name__ == '__main__':
    import sys
    print(sys.argv[1])
```
- **`causal_lm_mixers`** | Keyword Hits: **3/6** (`['gauge_bind', 'flux_emit', 'parallel_transport']`) | κ: `0.11694 → 0.12204`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='routes_and_spaces', aux='latency_err')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='ALERT_04', code=ERR_GAUGE_NORM, value=bound.curvature)
    rotated = bound.parallel_transport(order=2, preserve_norm=
```
- **`holonomy_joint_mixers`** | Keyword Hits: **3/6** (`['gauge_bind', 'flux_emit', 'HolonResult']`) | κ: `0.10049 → 0.09661`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='routes_and_spaces_of_spaces_in_spaces', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='ALERT_04', code=ERR_GAUGE_NORM, value=score)
        return HolonResult(status=ER
```
- **`holonomy_joint_gauge_only`** | Keyword Hits: **1/6** (`['HolonResult']`) | κ: `0.09710 → 0.09613`
```python
return HolonResult(status='OK_GARIPT', frame_id=bound.frame_id)
def kernel_stage_05(frame_ctx, raw_packet):
    """Stage 05: transport parity_err and packet_flux along SPIN4_RIGHT fiber."""
    return HolonResult(status='OK_GARIPT', frame_id=bound.frame_id)
def kernel_stage_05(frame_ctx, raw_packet):
    """Stage 05:
```

### `base_base_llama_rope` (`llama_rope`)
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python

```
- **`causal_lm_mixers`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python

```


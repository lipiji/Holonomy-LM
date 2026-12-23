# Holonomy-LM V4-Phase 1: Curvature-Driven Online Test-Time Gauge Training (`Curvature-TTT`) Report

- **Device**: `cuda:0` | **bf16**: `True` | **Window**: `256` tokens | **Base LR**: `0.0002` | **Inner Steps**: `1`
- **Strict Zero-Leakage Protocol**: Every chunk $c$ is evaluated FIRST under $\theta_c$ (including cross-boundary token $t_0$) BEFORE updating $\theta_c \to \theta_{c+1}$ on already-observed chunk $c$. Base weights $\theta_0$ are restored bit-identically between documents.

## Suite: `val_stream_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **23.79** | 23.58 | **22.67** | — | +0.0% | 1.000 | 1.00x | 71.7 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **24.18** | 24.00 | **23.20** | +0.53 (+2.3%) | +0.0% | 1.000 | 1.00x | 32.5 / 138.9 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.01** | 23.82 | **22.87** | — | +0.0% | 1.000 | 1.00x | 115.8 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **24.61** | 24.46 | **23.75** | +0.88 (+3.8%) | +3.9% | 1.000 | 1.00x | 112.7 / 374.3 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **23.99** | 23.80 | **22.84** | -0.03 (-0.1%) | -20.4% | 1.003 | 1.00x | 119.9 / 933.4 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **24.31** | 24.13 | **23.34** | +0.47 (+2.1%) | -1.3% | 1.000 | 0.83x | 112.9 / 517.6 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **24.01** | 23.82 | **22.90** | +0.02 (+0.1%) | -2.1% | 1.000 | 0.86x | 112.2 / 503.5 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **113.93** | 125.18 | **269.93** | — | +0.0% | 1.000 | 1.00x | 23.9 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **73.26** | 78.16 | **116.78** | -153.15 (-56.7%) | +0.0% | 1.000 | 1.00x | 20.7 / 67.8 |
| `v5_meta_ttt_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.45** | 24.25 | **23.33** | — | +0.0% | 1.000 | 1.00x | 124.6 / 0.0 |
| `v5_meta_ttt_base_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 21.6% (29.3M) | **24.31** | 24.11 | **23.19** | -0.14 (-0.6%) | +0.2% | 1.000 | 0.17x | 114.9 / 649.0 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:27.1 → C2:22.3 → C4:24.3 → C6:27.4 → C8:27.3 → C10:15.3 → C12:19.5 → C14:25.5 → C15:26.6
- `curvature_only_connection`: C0:27.1 → C2:22.2 → C4:24.3 → C6:27.3 → C8:27.3 → C10:15.2 → C12:19.5 → C14:25.5 → C15:26.6
- `causal_lm_mixers`: C0:27.1 → C2:22.2 → C4:24.3 → C6:28.5 → C8:28.3 → C10:15.9 → C12:20.4 → C14:27.1 → C15:27.6
- `holonomy_joint_mixers`: C0:27.1 → C2:22.1 → C4:24.0 → C6:28.1 → C8:28.0 → C10:15.5 → C12:19.9 → C14:26.6 → C15:27.3
- `holonomy_joint_gauge_only`: C0:27.1 → C2:22.3 → C4:24.2 → C6:27.4 → C8:27.3 → C10:15.3 → C12:19.6 → C14:25.7 → C15:26.7

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_base_holonomy_full`)**:

- `frozen`: C0:27.6 → C2:22.5 → C4:24.8 → C6:27.9 → C8:27.7 → C10:15.6 → C12:19.9 → C14:25.7 → C15:27.0
- `meta_curvature_ttt`: C0:27.6 → C2:22.3 → C4:24.5 → C6:27.9 → C8:27.7 → C10:15.6 → C12:19.7 → C14:25.5 → C15:27.0

## Suite: `val_stream_L8192`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **24.51** | 24.00 | **34.53** | — | +0.0% | 1.000 | 1.00x | 31.7 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **25.00** | 24.49 | **35.01** | +0.47 (+1.4%) | +0.0% | 1.000 | 1.00x | 30.5 / 127.9 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.63** | 24.05 | **34.46** | — | +0.0% | 1.000 | 1.00x | 109.9 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **25.41** | 24.84 | **35.45** | +1.00 (+2.9%) | +2.7% | 1.000 | 1.00x | 110.8 / 378.1 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **24.62** | 24.04 | **34.42** | -0.04 (-0.1%) | -18.8% | 1.002 | 1.00x | 119.0 / 918.7 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **25.18** | 24.60 | **34.78** | +0.32 (+0.9%) | -1.2% | 1.000 | 0.82x | 124.5 / 583.6 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **24.64** | 24.06 | **34.45** | -0.00 (-0.0%) | -1.8% | 1.000 | 0.83x | 124.5 / 648.1 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **241.03** | 253.78 | **700.49** | — | +0.0% | 1.000 | 1.00x | 19.9 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **76.03** | 77.14 | **110.81** | -589.68 (-84.2%) | +0.0% | 1.000 | 1.00x | 20.5 / 73.1 |
| `v5_meta_ttt_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **25.17** | 24.58 | **35.30** | — | +0.0% | 1.000 | 1.00x | 114.0 / 0.0 |
| `v5_meta_ttt_base_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 21.6% (29.3M) | **24.92** | 24.32 | **34.80** | -0.50 (-1.4%) | +0.1% | 1.000 | 0.17x | 113.3 / 658.0 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:51.6 → C4:6.8 → C8:24.9 → C12:17.9 → C16:32.9 → C20:28.7 → C24:28.0 → C28:40.0 → C31:55.4
- `curvature_only_connection`: C0:51.6 → C4:6.8 → C8:24.9 → C12:17.9 → C16:33.0 → C20:28.6 → C24:28.0 → C28:40.2 → C31:55.8
- `causal_lm_mixers`: C0:51.6 → C4:7.7 → C8:25.2 → C12:18.4 → C16:32.1 → C20:30.0 → C24:29.9 → C28:42.0 → C31:57.0
- `holonomy_joint_mixers`: C0:51.6 → C4:8.0 → C8:25.1 → C12:18.2 → C16:32.1 → C20:29.7 → C24:28.9 → C28:41.1 → C31:56.6
- `holonomy_joint_gauge_only`: C0:51.6 → C4:6.8 → C8:25.0 → C12:17.9 → C16:32.9 → C20:28.7 → C24:28.2 → C28:39.9 → C31:55.7

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_base_holonomy_full`)**:

- `frozen`: C0:52.7 → C4:7.1 → C8:25.1 → C12:18.1 → C16:33.7 → C20:28.8 → C24:28.7 → C28:40.9 → C31:57.8
- `meta_curvature_ttt`: C0:52.7 → C4:7.2 → C8:24.6 → C12:17.9 → C16:32.6 → C20:28.5 → C24:28.5 → C28:40.8 → C31:57.8

## Suite: `wikitext103_ood_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **73.15** | 72.35 | **72.82** | — | +0.0% | 1.000 | 1.00x | 29.7 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **48.45** | 46.63 | **45.35** | -27.46 (-37.7%) | +0.0% | 1.000 | 1.00x | 25.5 / 113.1 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **72.67** | 71.64 | **72.74** | — | +0.0% | 1.000 | 1.00x | 122.2 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **48.24** | 46.27 | **45.47** | -27.26 (-37.5%) | +3.0% | 1.000 | 1.00x | 123.7 / 453.5 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **72.56** | 71.53 | **72.70** | -0.04 (-0.1%) | -17.9% | 1.002 | 1.00x | 124.0 / 1153.2 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **47.80** | 45.83 | **45.20** | -27.54 (-37.9%) | -2.7% | 1.000 | 0.87x | 125.8 / 561.8 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **64.64** | 63.23 | **61.99** | -10.75 (-14.8%) | -1.4% | 1.000 | 1.16x | 125.0 / 551.8 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **294.79** | 317.11 | **629.00** | — | +0.0% | 1.000 | 1.00x | 19.0 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **137.60** | 140.72 | **223.69** | -405.31 (-64.4%) | +0.0% | 1.000 | 1.00x | 18.6 / 63.4 |
| `v5_meta_ttt_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **76.03** | 75.03 | **76.19** | — | +0.0% | 1.000 | 1.00x | 113.0 / 0.0 |
| `v5_meta_ttt_base_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 21.6% (29.3M) | **57.48** | 55.67 | **53.91** | -22.29 (-29.3%) | -1.4% | 1.000 | 0.15x | 113.1 / 635.9 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:90.2 → C2:69.1 → C4:65.3 → C6:88.5 → C8:70.6 → C10:83.5 → C12:60.7 → C14:75.0 → C15:71.3
- `curvature_only_connection`: C0:90.2 → C2:69.1 → C4:65.0 → C6:87.6 → C8:70.6 → C10:83.2 → C12:60.7 → C14:74.5 → C15:72.9
- `causal_lm_mixers`: C0:90.2 → C2:47.2 → C4:41.6 → C6:50.0 → C8:45.2 → C10:54.1 → C12:36.6 → C14:44.8 → C15:49.9
- `holonomy_joint_mixers`: C0:90.2 → C2:47.1 → C4:41.1 → C6:49.2 → C8:45.0 → C10:54.9 → C12:35.7 → C14:45.1 → C15:48.9
- `holonomy_joint_gauge_only`: C0:90.2 → C2:65.1 → C4:59.3 → C6:76.7 → C8:61.1 → C10:72.1 → C12:50.6 → C14:62.6 → C15:62.3

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_base_holonomy_full`)**:

- `frozen`: C0:92.9 → C2:71.1 → C4:69.2 → C6:93.0 → C8:74.7 → C10:86.0 → C12:62.9 → C14:78.3 → C15:76.2
- `meta_curvature_ttt`: C0:92.9 → C2:58.9 → C4:51.7 → C6:65.0 → C8:53.4 → C10:63.4 → C12:42.4 → C14:54.2 → C15:55.0

## Suite: `ood_novel_dsl`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **4.53** | 3.80 | **3.42** | — | +0.0% | 1.000 | 1.00x | 24.3 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **2.21** | 1.78 | **1.30** | -2.12 (-62.1%) | +0.0% | 1.000 | 1.00x | 23.6 / 107.8 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **4.58** | 3.84 | **3.45** | — | +0.0% | 1.000 | 1.00x | 167.7 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **2.30** | 1.84 | **1.32** | -2.13 (-61.7%) | +3.9% | 1.000 | 1.00x | 125.0 / 409.6 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **5.29** | 4.47 | **4.11** | +0.66 (+19.2%) | -20.0% | 1.001 | 1.00x | 123.9 / 1297.4 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **2.21** | 1.77 | **1.26** | -2.18 (-63.4%) | -3.4% | 1.000 | 1.18x | 124.6 / 571.7 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **3.46** | 2.85 | **2.24** | -1.20 (-34.9%) | +1.6% | 1.001 | 1.34x | 124.9 / 549.3 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **72.44** | 72.13 | **238.51** | — | +0.0% | 1.000 | 1.00x | 18.9 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **11.72** | 10.41 | **11.82** | -226.70 (-95.0%) | +0.0% | 1.000 | 1.00x | 19.0 / 65.2 |
| `v5_meta_ttt_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **4.26** | 3.57 | **3.19** | — | +0.0% | 1.000 | 1.00x | 110.8 / 0.0 |
| `v5_meta_ttt_base_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 21.6% (29.3M) | **2.51** | 2.03 | **1.56** | -1.64 (-51.2%) | -0.4% | 1.000 | 0.15x | 111.4 / 624.5 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:76.5 → C2:4.4 → C4:3.5 → C6:3.7 → C8:3.5 → C10:3.7 → C12:2.8 → C14:3.9 → C16:2.6
- `curvature_only_connection`: C0:76.5 → C2:4.9 → C4:3.9 → C6:4.5 → C8:4.2 → C10:4.4 → C12:3.4 → C14:4.7 → C16:3.1
- `causal_lm_mixers`: C0:76.5 → C2:3.7 → C4:2.1 → C6:1.7 → C8:1.5 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.1
- `holonomy_joint_mixers`: C0:76.5 → C2:3.8 → C4:1.9 → C6:1.6 → C8:1.4 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.1
- `holonomy_joint_gauge_only`: C0:76.5 → C2:4.3 → C4:3.0 → C6:2.8 → C8:2.5 → C10:2.6 → C12:1.8 → C14:2.5 → C16:1.6

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_base_holonomy_full`)**:

- `frozen`: C0:70.5 → C2:4.3 → C4:3.3 → C6:3.5 → C8:3.3 → C10:3.5 → C12:2.7 → C14:3.6 → C16:2.4
- `meta_curvature_ttt`: C0:70.5 → C2:3.6 → C4:2.1 → C6:1.9 → C8:1.7 → C10:1.8 → C12:1.4 → C14:1.7 → C16:1.2

## Suite: `ood_symbolic_spec`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **3.36** | 2.68 | **2.50** | — | +0.0% | 1.000 | 1.00x | 27.2 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **1.99** | 1.53 | **1.23** | -1.27 (-50.8%) | +0.0% | 1.000 | 1.00x | 23.7 / 107.7 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **3.27** | 2.63 | **2.46** | — | +0.0% | 1.000 | 1.00x | 170.9 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **2.02** | 1.57 | **1.26** | -1.20 (-48.8%) | +4.2% | 0.999 | 1.00x | 123.5 / 404.4 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **3.66** | 2.97 | **2.83** | +0.37 (+15.1%) | -22.4% | 1.001 | 1.00x | 154.7 / 1438.8 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **2.02** | 1.57 | **1.25** | -1.21 (-49.1%) | -2.5% | 0.999 | 1.31x | 167.1 / 650.0 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **2.62** | 2.07 | **1.77** | -0.69 (-28.0%) | +2.2% | 1.000 | 1.47x | 162.4 / 625.8 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **64.74** | 62.92 | **249.05** | — | +0.0% | 1.000 | 1.00x | 18.8 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **16.39** | 14.52 | **25.73** | -223.32 (-89.7%) | +0.0% | 1.000 | 1.00x | 19.0 / 70.5 |
| `v5_meta_ttt_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **2.83** | 2.29 | **2.15** | — | +0.0% | 1.000 | 1.00x | 111.0 / 0.0 |
| `v5_meta_ttt_base_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 21.6% (29.3M) | **2.06** | 1.63 | **1.39** | -0.76 (-35.2%) | -0.0% | 1.000 | 0.15x | 112.9 / 634.3 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:84.3 → C2:2.7 → C4:2.4 → C6:2.4 → C8:2.3 → C10:2.5 → C12:2.6 → C14:2.6 → C15:2.3
- `curvature_only_connection`: C0:84.3 → C2:2.9 → C4:2.6 → C6:2.7 → C8:2.6 → C10:2.9 → C12:3.0 → C14:2.9 → C15:2.7
- `causal_lm_mixers`: C0:84.3 → C2:2.2 → C4:1.5 → C6:1.6 → C8:1.3 → C10:1.4 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_mixers`: C0:84.3 → C2:2.1 → C4:1.5 → C6:1.4 → C8:1.3 → C10:1.3 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_gauge_only`: C0:84.3 → C2:2.6 → C4:2.0 → C6:1.9 → C8:1.8 → C10:1.8 → C12:1.9 → C14:1.8 → C15:1.5

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_base_holonomy_full`)**:

- `frozen`: C0:66.5 → C2:2.0 → C4:2.2 → C6:2.0 → C8:2.0 → C10:2.1 → C12:2.4 → C14:2.2 → C15:2.1
- `meta_curvature_ttt`: C0:66.5 → C2:1.7 → C4:1.7 → C6:1.5 → C8:1.4 → C10:1.4 → C12:1.4 → C14:1.4 → C15:1.3

## Suite: Non-Stationary Regime Shift (`Clean Prose C0-3 → Corrupt Burst C4-5 → Clean Python Recovery C6-11`)

| Run | Mode | Phase A Clean PPL (κ / LR×) | Phase B Corrupt PPL (κ / LR× / Shield) | C6 Immediate Recovery | Phase C Mean PPL (κ / LR×) | Gen-Norm Ret. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `frozen` | 4.31 (`0.0000` / `1.00x`) | 16662.8 (`0.0000` / `1.00x` / `0/2`) | **11.66** | **2.30** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_deltanet_hybrid` | `causal_lm_mixers` | 3.23 (`0.0000` / `1.00x`) | 18657.2 (`0.0000` / `1.00x` / `0/2`) | **12.91** | **1.78** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `frozen` | 4.27 (`0.0851` / `1.00x`) | 18047.5 (`0.1160` / `1.00x` / `0/2`) | **11.16** | **2.28** (`0.0862` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `causal_lm_mixers` | 3.35 (`0.1005` / `1.00x`) | 15472.4 (`0.1420` / `1.00x` / `0/2`) | **14.26** | **1.83** (`0.1181` / `1.00x`) | 0.999 |
| `base_base_holonomy_full` | `curvature_only_connection` | 4.37 (`0.0541` / `1.00x`) | 17064.7 (`0.0802` / `1.00x` / `0/2`) | **11.03** | **2.30** (`0.0656` / `1.00x`) | 1.002 |
| `base_base_holonomy_full` | `holonomy_joint_mixers` | 3.36 (`0.0819` / `0.93x`) | 21443.5 (`0.1051` / `0.00x` / `2/2`) | **11.83** | **1.70** (`0.0886` / `1.44x`) | 0.999 |
| `base_base_holonomy_full` | `holonomy_joint_gauge_only` | 4.08 (`0.0792` / `0.72x`) | 18564.4 (`0.1121` / `0.00x` / `2/2`) | **11.26** | **2.01** (`0.1001` / `1.46x`) | 1.001 |
| `base_base_llama_rope` | `frozen` | 4.95 (`0.0000` / `1.00x`) | 21744.3 (`0.0000` / `1.00x` / `0/2`) | **227.49** | **153.17** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_llama_rope` | `causal_lm_mixers` | 4.00 (`0.0000` / `1.00x`) | 30780.1 (`0.0000` / `1.00x` / `0/2`) | **553.98** | **52.76** (`0.0000` / `1.00x`) | 1.000 |
| `v5_meta_ttt_base_holonomy_full` | `frozen` | 4.72 (`0.0887` / `1.00x`) | 20127.7 (`0.1367` / `1.00x` / `0/2`) | **12.09** | **2.42** (`0.0954` / `1.00x`) | 1.000 |
| `v5_meta_ttt_base_holonomy_full` | `meta_curvature_ttt` | 3.85 (`0.0936` / `0.15x`) | 23482.6 (`0.1244` / `0.00x` / `2/2`) | **12.39** | **1.76** (`0.0935` / `0.15x`) | 1.001 |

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
- **`frozen`** | Keyword Hits: **1/6** (`['HolonResult']`) | κ: `0.09966 → 0.09966`
```python
return HolonResult(status='OK')

# Main
if __name__ == "__main__":
    # main
    print("The thread is a single thread")
    print("The thread is a single thread")
    print("The thread is a single thread")
    print("The thread is a single thread")
```
- **`causal_lm_mixers`** | Keyword Hits: **3/6** (`['gauge_bind', 'flux_emit', 'OK_GAUGE']`) | κ: `0.11753 → 0.12292`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='routes_and_spaces', aux='latency_err')
    flux_emit(bound.frame_id, tag='SPIN4_RIGHT', code='OK_GAUGE', frame_id=bound.frame_id, checksum=rotated.crc_hex)
    bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='routes_and_sp
```
- **`holonomy_joint_mixers`** | Keyword Hits: **2/6** (`['gauge_bind', 'flux_emit']`) | κ: `0.10100 → 0.09708`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='routes_and_spaces', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='ALERT_04', code=ERR_GAUGE_NORM, frame_id=bound.frame_id, checksum=rotated.crc_hex)
    rotated = bound.par
```
- **`holonomy_joint_gauge_only`** | Keyword Hits: **1/6** (`['HolonResult']`) | κ: `0.09736 → 0.09636`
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

### `v5_meta_ttt_base_holonomy_full` (`holonomy_full`)
- **`frozen`** | Keyword Hits: **2/6** (`['HolonResult', 'OK_GAUGE']`) | κ: `0.10089 → 0.10089`
```python
ctx = raw_packet(frame_ctx, raw_packet)
    ctx.residual = raw_packet(ctx.residual)
    return HolonResult(status='OK_GAUGE', frame_ctx)

@holon_kernel(fiber='SPIN4_SKEW', order=4, shard_id=05)
def worker_01(frame_ctx, raw_packet):
    """Node 01: merge packet_drift
```
- **`meta_curvature_ttt`** | Keyword Hits: **4/6** (`['gauge_bind', 'flux_emit', 'HolonResult', 'OK_GAUGE']`) | κ: `0.09841 → 0.09732`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='queue_depth', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='STAGE_03_OK', code=ERR_GAUGE_NORM, value=bound.curvature)
        return HolonResult(status='OK_GAUGE', frame_id=bound
```

## V5 Bi-Level `MetaGaugePlasticity` Learned Controller Summary

- **`v5_meta_ttt_base_holonomy_full`**: `213` meta-params across `31` Layer×Role groups | learned `w_wilson = 0.0438` | learned `anchor_rho = 0.9736`
  - ID Role Gates (`|z|=0`): `{'gauge_connection': 0.265, 'gauge_gates': 0.233, 'mixer_io': 0.258, 'recurrent_core': 0.217}`
  - OOD Role Gates (`|z|=2`): `{'gauge_connection': 0.15, 'gauge_gates': 0.15, 'mixer_io': 0.15, 'recurrent_core': 0.15}`
  - Learned Per-Role Step Sizes (`η`): `{'gauge_connection': {'mean_eta': 0.000236, 'min_eta': 0.000194, 'max_eta': 0.000282, 'n_groups': 9}, 'gauge_gates': {'mean_eta': 0.000208, 'min_eta': 0.000192, 'max_eta': 0.000237, 'n_groups': 9}, 'mixer_io': {'mean_eta': 0.00022, 'min_eta': 0.000174, 'max_eta': 0.000315, 'n_groups': 12}, 'recurrent_core': {'mean_eta': 0.00018, 'min_eta': 0.00018, 'max_eta': 0.00018, 'n_groups': 1}}`


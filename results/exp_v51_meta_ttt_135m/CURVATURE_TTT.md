# Holonomy-LM V4-Phase 1: Curvature-Driven Online Test-Time Gauge Training (`Curvature-TTT`) Report

- **Device**: `cuda:0` | **bf16**: `True` | **Window**: `256` tokens | **Base LR**: `0.0002` | **Inner Steps**: `1`
- **Strict Zero-Leakage Protocol**: Every chunk $c$ is evaluated FIRST under $\theta_c$ (including cross-boundary token $t_0$) BEFORE updating $\theta_c \to \theta_{c+1}$ on already-observed chunk $c$. Base weights $\theta_0$ are restored bit-identically between documents.

## Suite: `val_stream_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **23.79** | 23.58 | **22.67** | — | +0.0% | 1.000 | 1.00x | 52.4 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **24.18** | 24.00 | **23.20** | +0.53 (+2.3%) | +0.0% | 1.000 | 1.00x | 23.6 / 107.4 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.01** | 23.82 | **22.87** | — | +0.0% | 1.000 | 1.00x | 157.6 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **24.61** | 24.45 | **23.75** | +0.88 (+3.8%) | +3.9% | 1.000 | 1.00x | 157.1 / 467.3 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **24.00** | 23.80 | **22.85** | -0.03 (-0.1%) | -20.4% | 1.003 | 1.00x | 127.6 / 1028.3 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **24.31** | 24.13 | **23.34** | +0.47 (+2.0%) | -1.3% | 1.000 | 0.83x | 123.1 / 552.8 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **24.01** | 23.82 | **22.90** | +0.02 (+0.1%) | -2.1% | 1.000 | 0.86x | 153.3 / 604.1 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **113.93** | 125.18 | **269.93** | — | +0.0% | 1.000 | 1.00x | 17.8 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **73.27** | 78.17 | **116.79** | -153.14 (-56.7%) | +0.0% | 1.000 | 1.00x | 17.8 / 59.0 |
| `v5_meta_ttt_v51_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.01** | 23.82 | **22.87** | — | +0.0% | 1.000 | 1.00x | 109.3 / 0.0 |
| `v5_meta_ttt_v51_base_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 21.6% (29.3M) | **24.05** | 23.86 | **23.00** | +0.13 (+0.6%) | -0.9% | 1.000 | 0.17x | 110.3 / 506.0 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:27.1 → C2:22.3 → C4:24.3 → C6:27.4 → C8:27.3 → C10:15.3 → C12:19.5 → C14:25.5 → C15:26.6
- `curvature_only_connection`: C0:27.1 → C2:22.2 → C4:24.3 → C6:27.3 → C8:27.3 → C10:15.2 → C12:19.5 → C14:25.5 → C15:26.6
- `causal_lm_mixers`: C0:27.1 → C2:22.2 → C4:24.3 → C6:28.5 → C8:28.2 → C10:15.9 → C12:20.4 → C14:27.1 → C15:27.6
- `holonomy_joint_mixers`: C0:27.1 → C2:22.1 → C4:24.0 → C6:28.1 → C8:28.0 → C10:15.5 → C12:19.9 → C14:26.7 → C15:27.3
- `holonomy_joint_gauge_only`: C0:27.1 → C2:22.3 → C4:24.2 → C6:27.4 → C8:27.4 → C10:15.3 → C12:19.6 → C14:25.7 → C15:26.7

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_v51_base_holonomy_full`)**:

- `frozen`: C0:27.1 → C2:22.3 → C4:24.3 → C6:27.4 → C8:27.3 → C10:15.3 → C12:19.5 → C14:25.5 → C15:26.6
- `meta_curvature_ttt`: C0:27.1 → C2:22.1 → C4:24.1 → C6:27.7 → C8:27.7 → C10:15.7 → C12:19.3 → C14:25.8 → C15:27.0

## Suite: `val_stream_L8192`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **24.51** | 24.00 | **34.53** | — | +0.0% | 1.000 | 1.00x | 23.9 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **25.00** | 24.50 | **35.00** | +0.47 (+1.4%) | +0.0% | 1.000 | 1.00x | 23.5 / 109.2 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.63** | 24.05 | **34.46** | — | +0.0% | 1.000 | 1.00x | 168.0 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **25.41** | 24.84 | **35.45** | +0.99 (+2.9%) | +2.8% | 1.000 | 1.00x | 170.6 / 523.8 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **24.62** | 24.04 | **34.43** | -0.03 (-0.1%) | -18.8% | 1.002 | 1.00x | 170.7 / 1098.8 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **25.17** | 24.60 | **34.77** | +0.31 (+0.9%) | -1.2% | 1.000 | 0.82x | 130.1 / 588.3 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **24.64** | 24.06 | **34.45** | -0.01 (-0.0%) | -1.8% | 1.000 | 0.83x | 122.2 / 553.6 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **241.03** | 253.78 | **700.49** | — | +0.0% | 1.000 | 1.00x | 19.4 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **76.04** | 77.16 | **110.84** | -589.65 (-84.2%) | +0.0% | 1.000 | 1.00x | 19.7 / 67.9 |
| `v5_meta_ttt_v51_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.63** | 24.05 | **34.46** | — | +0.0% | 1.000 | 1.00x | 110.7 / 0.0 |
| `v5_meta_ttt_v51_base_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 21.6% (29.3M) | **24.64** | 24.06 | **34.19** | -0.27 (-0.8%) | -0.8% | 1.000 | 0.17x | 115.7 / 547.9 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:51.6 → C4:6.8 → C8:24.9 → C12:17.9 → C16:32.9 → C20:28.7 → C24:28.0 → C28:40.0 → C31:55.4
- `curvature_only_connection`: C0:51.6 → C4:6.8 → C8:24.8 → C12:18.0 → C16:33.0 → C20:28.6 → C24:28.0 → C28:40.2 → C31:55.7
- `causal_lm_mixers`: C0:51.6 → C4:7.7 → C8:25.2 → C12:18.4 → C16:32.1 → C20:30.0 → C24:29.9 → C28:42.0 → C31:57.0
- `holonomy_joint_mixers`: C0:51.6 → C4:8.0 → C8:25.1 → C12:18.2 → C16:32.1 → C20:29.7 → C24:28.9 → C28:41.1 → C31:56.6
- `holonomy_joint_gauge_only`: C0:51.6 → C4:6.8 → C8:25.0 → C12:17.9 → C16:32.9 → C20:28.7 → C24:28.2 → C28:39.9 → C31:55.7

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_v51_base_holonomy_full`)**:

- `frozen`: C0:51.6 → C4:6.8 → C8:24.9 → C12:17.9 → C16:32.9 → C20:28.7 → C24:28.0 → C28:40.0 → C31:55.4
- `meta_curvature_ttt`: C0:51.6 → C4:7.4 → C8:24.5 → C12:17.6 → C16:31.8 → C20:28.4 → C24:28.2 → C28:40.3 → C31:55.4

## Suite: `wikitext103_ood_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **73.15** | 72.35 | **72.82** | — | +0.0% | 1.000 | 1.00x | 22.9 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **48.33** | 46.50 | **45.12** | -27.70 (-38.0%) | +0.0% | 1.000 | 1.00x | 22.9 / 102.3 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **72.67** | 71.64 | **72.74** | — | +0.0% | 1.000 | 1.00x | 120.4 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **48.28** | 46.31 | **45.56** | -27.18 (-37.4%) | +2.9% | 1.000 | 1.00x | 121.5 / 399.5 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **72.55** | 71.51 | **72.70** | -0.04 (-0.1%) | -17.8% | 1.002 | 1.00x | 119.9 / 916.3 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **47.84** | 45.87 | **45.26** | -27.47 (-37.8%) | -2.7% | 1.000 | 0.87x | 162.5 / 630.3 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **64.65** | 63.24 | **62.00** | -10.74 (-14.8%) | -1.4% | 1.000 | 1.16x | 160.5 / 609.5 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **294.79** | 317.11 | **629.00** | — | +0.0% | 1.000 | 1.00x | 17.6 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **137.62** | 140.74 | **223.76** | -405.24 (-64.4%) | +0.0% | 1.000 | 1.00x | 17.7 / 59.1 |
| `v5_meta_ttt_v51_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **72.67** | 71.64 | **72.74** | — | +0.0% | 1.000 | 1.00x | 119.9 / 0.0 |
| `v5_meta_ttt_v51_base_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 21.6% (29.3M) | **51.84** | 49.97 | **48.44** | -24.30 (-33.4%) | -2.9% | 1.000 | 0.17x | 128.1 / 626.2 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:90.2 → C2:69.1 → C4:65.3 → C6:88.5 → C8:70.6 → C10:83.5 → C12:60.7 → C14:75.0 → C15:71.3
- `curvature_only_connection`: C0:90.2 → C2:69.1 → C4:65.0 → C6:87.6 → C8:70.7 → C10:83.2 → C12:60.7 → C14:74.5 → C15:73.0
- `causal_lm_mixers`: C0:90.2 → C2:47.2 → C4:41.7 → C6:50.0 → C8:45.2 → C10:54.6 → C12:36.6 → C14:44.9 → C15:49.9
- `holonomy_joint_mixers`: C0:90.2 → C2:47.1 → C4:41.1 → C6:49.2 → C8:45.0 → C10:54.8 → C12:35.7 → C14:45.6 → C15:49.2
- `holonomy_joint_gauge_only`: C0:90.2 → C2:65.1 → C4:59.2 → C6:76.7 → C8:61.1 → C10:72.1 → C12:50.6 → C14:62.6 → C15:62.3

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_v51_base_holonomy_full`)**:

- `frozen`: C0:90.2 → C2:69.1 → C4:65.3 → C6:88.5 → C8:70.6 → C10:83.5 → C12:60.7 → C14:75.0 → C15:71.3
- `meta_curvature_ttt`: C0:90.2 → C2:52.8 → C4:46.2 → C6:56.4 → C8:47.3 → C10:57.4 → C12:37.8 → C14:48.8 → C15:50.0

## Suite: `ood_novel_dsl`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **4.53** | 3.80 | **3.42** | — | +0.0% | 1.000 | 1.00x | 23.1 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **2.21** | 1.78 | **1.30** | -2.12 (-62.1%) | +0.0% | 1.000 | 1.00x | 22.9 / 103.2 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **4.58** | 3.84 | **3.45** | — | +0.0% | 1.000 | 1.00x | 161.4 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **2.30** | 1.84 | **1.32** | -2.13 (-61.7%) | +3.8% | 1.000 | 1.00x | 159.6 / 478.8 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **5.29** | 4.47 | **4.11** | +0.66 (+19.2%) | -20.0% | 1.001 | 1.00x | 167.1 / 1070.0 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **2.21** | 1.77 | **1.26** | -2.18 (-63.4%) | -3.3% | 1.000 | 1.18x | 152.5 / 625.2 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **3.46** | 2.85 | **2.24** | -1.20 (-34.9%) | +1.6% | 1.001 | 1.34x | 121.1 / 543.3 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **72.44** | 72.13 | **238.51** | — | +0.0% | 1.000 | 1.00x | 17.8 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **11.71** | 10.40 | **11.80** | -226.72 (-95.1%) | +0.0% | 1.000 | 1.00x | 17.7 / 58.5 |
| `v5_meta_ttt_v51_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **4.58** | 3.84 | **3.45** | — | +0.0% | 1.000 | 1.00x | 117.8 / 0.0 |
| `v5_meta_ttt_v51_base_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 21.6% (29.3M) | **2.42** | 1.95 | **1.42** | -2.02 (-58.7%) | -2.8% | 1.000 | 0.29x | 122.1 / 653.3 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:76.5 → C2:4.4 → C4:3.5 → C6:3.7 → C8:3.5 → C10:3.7 → C12:2.8 → C14:3.9 → C16:2.6
- `curvature_only_connection`: C0:76.5 → C2:4.9 → C4:3.9 → C6:4.5 → C8:4.2 → C10:4.4 → C12:3.4 → C14:4.7 → C16:3.1
- `causal_lm_mixers`: C0:76.5 → C2:3.7 → C4:2.1 → C6:1.7 → C8:1.5 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.1
- `holonomy_joint_mixers`: C0:76.5 → C2:3.8 → C4:2.0 → C6:1.6 → C8:1.4 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.1
- `holonomy_joint_gauge_only`: C0:76.5 → C2:4.3 → C4:3.0 → C6:2.8 → C8:2.5 → C10:2.5 → C12:1.8 → C14:2.5 → C16:1.6

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_v51_base_holonomy_full`)**:

- `frozen`: C0:76.5 → C2:4.4 → C4:3.5 → C6:3.7 → C8:3.5 → C10:3.7 → C12:2.8 → C14:3.9 → C16:2.6
- `meta_curvature_ttt`: C0:76.5 → C2:4.1 → C4:2.1 → C6:1.8 → C8:1.6 → C10:1.7 → C12:1.3 → C14:1.5 → C16:1.1

## Suite: `ood_symbolic_spec`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **3.36** | 2.68 | **2.50** | — | +0.0% | 1.000 | 1.00x | 23.1 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **1.99** | 1.54 | **1.23** | -1.27 (-50.7%) | +0.0% | 1.000 | 1.00x | 23.1 / 103.2 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **3.27** | 2.63 | **2.46** | — | +0.0% | 1.000 | 1.00x | 119.8 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **2.00** | 1.56 | **1.26** | -1.20 (-48.8%) | +3.8% | 0.998 | 1.00x | 127.3 / 414.3 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **3.66** | 2.97 | **2.83** | +0.37 (+15.2%) | -22.4% | 1.001 | 1.00x | 112.7 / 878.2 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **2.02** | 1.57 | **1.25** | -1.21 (-49.1%) | -2.6% | 0.998 | 1.31x | 119.4 / 544.0 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **2.62** | 2.07 | **1.77** | -0.69 (-27.9%) | +2.2% | 1.000 | 1.47x | 115.3 / 527.9 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **64.74** | 62.92 | **249.05** | — | +0.0% | 1.000 | 1.00x | 17.7 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **16.43** | 14.56 | **25.81** | -223.24 (-89.6%) | +0.0% | 1.000 | 1.00x | 17.6 / 58.3 |
| `v5_meta_ttt_v51_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **3.27** | 2.63 | **2.46** | — | +0.0% | 1.000 | 1.00x | 119.3 / 0.0 |
| `v5_meta_ttt_v51_base_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 21.6% (29.3M) | **2.11** | 1.64 | **1.37** | -1.09 (-44.2%) | -2.2% | 1.000 | 0.23x | 121.5 / 571.0 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:84.3 → C2:2.7 → C4:2.4 → C6:2.4 → C8:2.3 → C10:2.5 → C12:2.6 → C14:2.6 → C15:2.3
- `curvature_only_connection`: C0:84.3 → C2:2.9 → C4:2.6 → C6:2.7 → C8:2.7 → C10:2.9 → C12:3.0 → C14:2.9 → C15:2.7
- `causal_lm_mixers`: C0:84.3 → C2:2.2 → C4:1.5 → C6:1.4 → C8:1.3 → C10:1.3 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_mixers`: C0:84.3 → C2:2.1 → C4:1.5 → C6:1.4 → C8:1.3 → C10:1.3 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_gauge_only`: C0:84.3 → C2:2.6 → C4:2.0 → C6:1.9 → C8:1.8 → C10:1.8 → C12:1.9 → C14:1.8 → C15:1.5

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_v51_base_holonomy_full`)**:

- `frozen`: C0:84.3 → C2:2.7 → C4:2.4 → C6:2.4 → C8:2.3 → C10:2.5 → C12:2.6 → C14:2.6 → C15:2.3
- `meta_curvature_ttt`: C0:84.3 → C2:2.1 → C4:1.6 → C6:1.5 → C8:1.4 → C10:1.4 → C12:1.4 → C14:1.4 → C15:1.3

## Suite: Non-Stationary Regime Shift (`Clean Prose C0-3 → Corrupt Burst C4-5 → Clean Python Recovery C6-11`)

| Run | Mode | Phase A Clean PPL (κ / LR×) | Phase B Corrupt PPL (κ / LR× / Shield) | C6 Immediate Recovery | Phase C Mean PPL (κ / LR×) | Gen-Norm Ret. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `frozen` | 4.31 (`0.0000` / `1.00x`) | 16662.8 (`0.0000` / `1.00x` / `0/2`) | **11.66** | **2.30** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_deltanet_hybrid` | `causal_lm_mixers` | 3.23 (`0.0000` / `1.00x`) | 18665.4 (`0.0000` / `1.00x` / `0/2`) | **12.91** | **1.78** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `frozen` | 4.27 (`0.0851` / `1.00x`) | 18047.5 (`0.1160` / `1.00x` / `0/2`) | **11.16** | **2.28** (`0.0862` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `causal_lm_mixers` | 3.35 (`0.1005` / `1.00x`) | 15466.9 (`0.1420` / `1.00x` / `0/2`) | **14.25** | **1.83** (`0.1181` / `1.00x`) | 0.999 |
| `base_base_holonomy_full` | `curvature_only_connection` | 4.37 (`0.0541` / `1.00x`) | 17070.1 (`0.0802` / `1.00x` / `0/2`) | **11.03** | **2.30** (`0.0656` / `1.00x`) | 1.002 |
| `base_base_holonomy_full` | `holonomy_joint_mixers` | 3.36 (`0.0819` / `0.93x`) | 21429.6 (`0.1051` / `0.00x` / `2/2`) | **11.86** | **1.71** (`0.0887` / `1.44x`) | 0.999 |
| `base_base_holonomy_full` | `holonomy_joint_gauge_only` | 4.08 (`0.0791` / `0.72x`) | 18578.5 (`0.1120` / `0.00x` / `2/2`) | **11.26** | **2.01** (`0.1000` / `1.46x`) | 1.001 |
| `base_base_llama_rope` | `frozen` | 4.95 (`0.0000` / `1.00x`) | 21744.3 (`0.0000` / `1.00x` / `0/2`) | **227.49** | **153.17** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_llama_rope` | `causal_lm_mixers` | 4.00 (`0.0000` / `1.00x`) | 30716.6 (`0.0000` / `1.00x` / `0/2`) | **549.82** | **52.72** (`0.0000` / `1.00x`) | 1.000 |
| `v5_meta_ttt_v51_base_holonomy_full` | `frozen` | 4.27 (`0.0851` / `1.00x`) | 18047.5 (`0.1160` / `1.00x` / `0/2`) | **11.16** | **2.28** (`0.0862` / `1.00x`) | 1.000 |
| `v5_meta_ttt_v51_base_holonomy_full` | `meta_curvature_ttt` | 3.61 (`0.0873` / `0.16x`) | 20218.5 (`0.1052` / `0.00x` / `2/2`) | **11.15** | **1.77** (`0.0839` / `0.20x`) | 1.001 |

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
- **`causal_lm_mixers`** | Keyword Hits: **2/6** (`['gauge_bind', 'flux_emit']`) | κ: `0.11743 → 0.12282`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='routes_and_spaces', aux='layers_and_spaces', aux='layers_and_spaces', aux='layers_and_spaces', aux='layers_and_spaces', aux='layers_and_spaces')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='STAGE_
```
- **`holonomy_joint_mixers`** | Keyword Hits: **2/6** (`['gauge_bind', 'flux_emit']`) | κ: `0.10097 → 0.09704`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='routes_and_spaces', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='ALERT_04', code=ERR_GAUGE_NORM, frame_id=bound.frame_id, checksum=rotated.crc_hex)
    rotated = bound.par
```
- **`holonomy_joint_gauge_only`** | Keyword Hits: **1/6** (`['HolonResult']`) | κ: `0.09741 → 0.09636`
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

### `v5_meta_ttt_v51_base_holonomy_full` (`holonomy_full`)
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
- **`meta_curvature_ttt`** | Keyword Hits: **4/6** (`['gauge_bind', 'flux_emit', 'HolonResult', 'OK_GAUGE']`) | κ: `0.09727 → 0.09141`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='queue_depth', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='ALERT_04', code=ERR_GAUGE_NORM, value=bound.curvature)
        return HolonResult(status='OK_GAUGE', frame_id=bound.frame
```

## V5 Bi-Level `MetaGaugePlasticity` Learned Controller Summary

- **`v5_meta_ttt_v51_base_holonomy_full`**: `229` meta-params across `31` Layer×Role groups | learned `w_wilson = 0.0570` | learned `anchor_rho = 0.9729`
  - ID Role Gates (`|z|=0, ce=3.1`): `{'gauge_connection': 0.221, 'gauge_gates': 0.249, 'mixer_io': 0.361, 'recurrent_core': 0.218}`
  - OOD-DSL Role Gates (`|z|=2.2, ce=1.5`): `{'gauge_connection': 0.089, 'gauge_gates': 0.1, 'mixer_io': 0.161, 'recurrent_core': 0.09}`
  - OOD-Prose Role Gates (`|z|=1.8, ce=4.3`): `{'gauge_connection': 0.086, 'gauge_gates': 0.094, 'mixer_io': 0.14, 'recurrent_core': 0.087}`
  - Learned Per-Role Step Sizes (`η`): `{'gauge_connection': {'mean_eta': 0.000308, 'min_eta': 0.00025, 'max_eta': 0.000377, 'n_groups': 9}, 'gauge_gates': {'mean_eta': 0.000277, 'min_eta': 0.000227, 'max_eta': 0.000357, 'n_groups': 9}, 'mixer_io': {'mean_eta': 0.000303, 'min_eta': 0.000232, 'max_eta': 0.000426, 'n_groups': 12}, 'recurrent_core': {'mean_eta': 0.000247, 'min_eta': 0.000247, 'max_eta': 0.000247, 'n_groups': 1}}`


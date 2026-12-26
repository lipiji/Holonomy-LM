# Holonomy-LM V4-Phase 1: Curvature-Driven Online Test-Time Gauge Training (`Curvature-TTT`) Report

- **Device**: `cuda:0` | **bf16**: `True` | **Window**: `256` tokens | **Base LR**: `0.0002` | **Inner Steps**: `1`
- **Strict Zero-Leakage Protocol**: Every chunk $c$ is evaluated FIRST under $\theta_c$ (including cross-boundary token $t_0$) BEFORE updating $\theta_c \to \theta_{c+1}$ on already-observed chunk $c$. Base weights $\theta_0$ are restored bit-identically between documents.

## Suite: `val_stream_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **23.79** | 23.58 | **22.67** | — | +0.0% | 1.000 | 1.00x | 53.5 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **24.18** | 24.00 | **23.20** | +0.53 (+2.3%) | +0.0% | 1.000 | 1.00x | 23.3 / 106.8 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.01** | 23.82 | **22.87** | — | +0.0% | 1.000 | 1.00x | 117.8 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **24.61** | 24.45 | **23.74** | +0.87 (+3.8%) | +3.9% | 1.000 | 1.00x | 115.2 / 377.8 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **24.00** | 23.80 | **22.84** | -0.04 (-0.2%) | -20.4% | 1.003 | 1.00x | 116.8 / 905.1 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **24.30** | 24.13 | **23.34** | +0.46 (+2.0%) | -1.3% | 1.000 | 0.83x | 117.8 / 531.9 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **24.02** | 23.82 | **22.90** | +0.02 (+0.1%) | -2.1% | 1.000 | 0.86x | 116.2 / 520.9 |
| `base_base_holonomy_v6` | `holonomy_v6` | `frozen` | 0% | **23.54** | 23.39 | **22.43** | — | +0.0% | 1.000 | 1.00x | 134.9 / 0.0 |
| `base_base_holonomy_v6` | `holonomy_v6` | `causal_lm_mixers` | 21.1% (28.8M) | **24.03** | 23.91 | **23.06** | +0.63 (+2.8%) | +2.8% | 1.002 | 1.00x | 137.5 / 467.4 |
| `base_base_holonomy_v6` | `holonomy_v6` | `curvature_only_connection` | 0.8% (1.1M) | **23.56** | 23.41 | **22.45** | +0.02 (+0.1%) | -16.6% | 1.000 | 1.00x | 138.6 / 1065.3 |
| `base_base_holonomy_v6` | `holonomy_v6` | `holonomy_joint_mixers` | 20.9% (28.5M) | **23.94** | 23.81 | **22.96** | +0.53 (+2.3%) | -1.1% | 1.002 | 0.92x | 137.2 / 627.6 |
| `base_base_holonomy_v6` | `holonomy_v6` | `holonomy_joint_gauge_only` | 1.4% (1.9M) | **23.55** | 23.40 | **22.46** | +0.03 (+0.1%) | -1.1% | 1.000 | 0.88x | 138.7 / 614.9 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **113.93** | 125.18 | **269.93** | — | +0.0% | 1.000 | 1.00x | 18.2 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **73.28** | 78.19 | **116.83** | -153.09 (-56.7%) | +0.0% | 1.000 | 1.00x | 18.3 / 60.9 |
| `v5_meta_ttt_base_holonomy_v6` | `holonomy_v6` | `frozen` | 0% | **23.54** | 23.39 | **22.43** | — | +0.0% | 1.000 | 1.00x | 135.2 / 0.0 |
| `v5_meta_ttt_base_holonomy_v6` | `holonomy_v6` | `meta_curvature_ttt` | 20.9% (28.5M) | **23.49** | 23.33 | **22.40** | -0.03 (-0.1%) | -1.1% | 1.000 | 0.12x | 137.6 / 632.8 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:27.1 → C2:22.3 → C4:24.3 → C6:27.4 → C8:27.3 → C10:15.3 → C12:19.5 → C14:25.5 → C15:26.6
- `curvature_only_connection`: C0:27.1 → C2:22.3 → C4:24.3 → C6:27.3 → C8:27.3 → C10:15.2 → C12:19.5 → C14:25.5 → C15:26.6
- `causal_lm_mixers`: C0:27.1 → C2:22.2 → C4:24.3 → C6:28.4 → C8:28.3 → C10:15.9 → C12:20.4 → C14:27.0 → C15:27.6
- `holonomy_joint_mixers`: C0:27.1 → C2:22.0 → C4:24.0 → C6:28.1 → C8:27.9 → C10:15.5 → C12:19.9 → C14:26.6 → C15:27.3
- `holonomy_joint_gauge_only`: C0:27.1 → C2:22.3 → C4:24.2 → C6:27.4 → C8:27.4 → C10:15.3 → C12:19.6 → C14:25.7 → C15:26.7

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_v6`)**:

- `frozen`: C0:26.0 → C2:22.0 → C4:24.5 → C6:26.4 → C8:27.8 → C10:14.9 → C12:19.1 → C14:24.9 → C15:25.4
- `curvature_only_connection`: C0:26.0 → C2:21.9 → C4:24.5 → C6:26.4 → C8:27.8 → C10:14.9 → C12:19.1 → C14:24.9 → C15:25.4
- `causal_lm_mixers`: C0:26.0 → C2:22.1 → C4:24.2 → C6:27.3 → C8:28.5 → C10:15.5 → C12:19.5 → C14:25.7 → C15:26.0
- `holonomy_joint_mixers`: C0:26.0 → C2:22.1 → C4:24.2 → C6:27.2 → C8:28.4 → C10:15.4 → C12:19.5 → C14:25.5 → C15:25.9
- `holonomy_joint_gauge_only`: C0:26.0 → C2:22.0 → C4:24.4 → C6:26.5 → C8:27.8 → C10:15.0 → C12:19.2 → C14:24.9 → C15:25.4

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_base_holonomy_v6`)**:

- `frozen`: C0:26.0 → C2:22.0 → C4:24.5 → C6:26.4 → C8:27.8 → C10:14.9 → C12:19.1 → C14:24.9 → C15:25.4
- `meta_curvature_ttt`: C0:26.0 → C2:21.9 → C4:24.2 → C6:26.4 → C8:27.8 → C10:14.9 → C12:19.0 → C14:24.8 → C15:25.4

## Suite: `val_stream_L8192`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **24.51** | 24.00 | **34.53** | — | +0.0% | 1.000 | 1.00x | 23.7 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **25.00** | 24.49 | **35.00** | +0.47 (+1.3%) | +0.0% | 1.000 | 1.00x | 23.6 / 110.2 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.63** | 24.05 | **34.46** | — | +0.0% | 1.000 | 1.00x | 114.4 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **25.42** | 24.84 | **35.46** | +1.00 (+2.9%) | +2.7% | 1.000 | 1.00x | 115.4 / 390.9 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **24.61** | 24.04 | **34.42** | -0.04 (-0.1%) | -18.8% | 1.002 | 1.00x | 117.1 / 905.2 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **25.18** | 24.61 | **34.78** | +0.32 (+0.9%) | -1.2% | 1.000 | 0.82x | 116.0 / 550.4 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **24.64** | 24.06 | **34.45** | -0.01 (-0.0%) | -1.8% | 1.000 | 0.83x | 116.0 / 533.4 |
| `base_base_holonomy_v6` | `holonomy_v6` | `frozen` | 0% | **24.14** | 23.61 | **33.65** | — | +0.0% | 1.000 | 1.00x | 135.7 / 0.0 |
| `base_base_holonomy_v6` | `holonomy_v6` | `causal_lm_mixers` | 21.1% (28.8M) | **24.80** | 24.28 | **34.44** | +0.79 (+2.4%) | +1.8% | 1.002 | 1.00x | 138.2 / 484.5 |
| `base_base_holonomy_v6` | `holonomy_v6` | `curvature_only_connection` | 0.8% (1.1M) | **24.16** | 23.63 | **33.70** | +0.04 (+0.1%) | -16.1% | 1.000 | 1.00x | 140.4 / 1072.2 |
| `base_base_holonomy_v6` | `holonomy_v6` | `holonomy_joint_mixers` | 20.9% (28.5M) | **24.77** | 24.25 | **34.36** | +0.71 (+2.1%) | -1.5% | 1.001 | 0.93x | 139.4 / 651.5 |
| `base_base_holonomy_v6` | `holonomy_v6` | `holonomy_joint_gauge_only` | 1.4% (1.9M) | **24.14** | 23.61 | **33.62** | -0.03 (-0.1%) | -1.2% | 1.000 | 0.82x | 139.0 / 639.0 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **241.03** | 253.78 | **700.49** | — | +0.0% | 1.000 | 1.00x | 19.8 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **76.03** | 77.14 | **110.78** | -589.71 (-84.2%) | +0.0% | 1.000 | 1.00x | 19.9 / 68.7 |
| `v5_meta_ttt_base_holonomy_v6` | `holonomy_v6` | `frozen` | 0% | **24.14** | 23.61 | **33.65** | — | +0.0% | 1.000 | 1.00x | 135.9 / 0.0 |
| `v5_meta_ttt_base_holonomy_v6` | `holonomy_v6` | `meta_curvature_ttt` | 20.9% (28.5M) | **24.11** | 23.58 | **33.38** | -0.28 (-0.8%) | -1.1% | 1.001 | 0.13x | 137.5 / 653.1 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:51.6 → C4:6.8 → C8:24.9 → C12:17.9 → C16:32.9 → C20:28.7 → C24:28.0 → C28:40.0 → C31:55.4
- `curvature_only_connection`: C0:51.6 → C4:6.8 → C8:24.9 → C12:17.9 → C16:33.0 → C20:28.6 → C24:28.0 → C28:40.2 → C31:55.8
- `causal_lm_mixers`: C0:51.6 → C4:7.7 → C8:25.2 → C12:18.4 → C16:32.1 → C20:30.0 → C24:29.9 → C28:42.0 → C31:57.1
- `holonomy_joint_mixers`: C0:51.6 → C4:8.0 → C8:25.1 → C12:18.2 → C16:32.1 → C20:29.7 → C24:28.9 → C28:41.1 → C31:56.5
- `holonomy_joint_gauge_only`: C0:51.6 → C4:6.8 → C8:25.0 → C12:17.9 → C16:32.9 → C20:28.7 → C24:28.1 → C28:39.9 → C31:55.7

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_v6`)**:

- `frozen`: C0:48.1 → C4:7.0 → C8:24.7 → C12:18.1 → C16:33.2 → C20:25.9 → C24:29.1 → C28:38.0 → C31:55.8
- `curvature_only_connection`: C0:48.1 → C4:7.0 → C8:24.6 → C12:18.1 → C16:33.0 → C20:26.0 → C24:29.1 → C28:38.3 → C31:55.8
- `causal_lm_mixers`: C0:48.1 → C4:7.4 → C8:24.8 → C12:18.7 → C16:32.5 → C20:26.7 → C24:29.9 → C28:40.4 → C31:56.3
- `holonomy_joint_mixers`: C0:48.1 → C4:7.5 → C8:24.9 → C12:18.7 → C16:32.5 → C20:26.5 → C24:29.8 → C28:40.2 → C31:56.4
- `holonomy_joint_gauge_only`: C0:48.1 → C4:7.0 → C8:24.7 → C12:18.1 → C16:33.1 → C20:25.9 → C24:29.2 → C28:38.1 → C31:55.8

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_base_holonomy_v6`)**:

- `frozen`: C0:48.1 → C4:7.0 → C8:24.7 → C12:18.1 → C16:33.2 → C20:25.9 → C24:29.1 → C28:38.0 → C31:55.8
- `meta_curvature_ttt`: C0:48.1 → C4:7.2 → C8:24.5 → C12:18.1 → C16:32.5 → C20:25.7 → C24:28.9 → C28:38.2 → C31:55.1

## Suite: `wikitext103_ood_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **73.15** | 72.35 | **72.82** | — | +0.0% | 1.000 | 1.00x | 23.1 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **48.44** | 46.61 | **45.32** | -27.50 (-37.8%) | +0.0% | 1.000 | 1.00x | 23.8 / 108.2 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **72.67** | 71.64 | **72.74** | — | +0.0% | 1.000 | 1.00x | 116.2 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **48.30** | 46.34 | **45.61** | -27.13 (-37.3%) | +3.0% | 1.000 | 1.00x | 116.0 / 379.1 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **72.56** | 71.52 | **72.72** | -0.02 (-0.0%) | -17.9% | 1.002 | 1.00x | 117.4 / 911.0 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **47.83** | 45.85 | **45.24** | -27.50 (-37.8%) | -2.7% | 1.000 | 0.87x | 116.2 / 532.8 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **64.65** | 63.24 | **62.00** | -10.74 (-14.8%) | -1.4% | 1.000 | 1.16x | 115.7 / 515.5 |
| `base_base_holonomy_v6` | `holonomy_v6` | `frozen` | 0% | **91.79** | 91.38 | **88.66** | — | +0.0% | 1.000 | 1.00x | 135.9 / 0.0 |
| `base_base_holonomy_v6` | `holonomy_v6` | `causal_lm_mixers` | 21.1% (28.8M) | **51.36** | 49.20 | **44.26** | -44.40 (-50.1%) | +1.1% | 0.997 | 1.00x | 137.9 / 467.5 |
| `base_base_holonomy_v6` | `holonomy_v6` | `curvature_only_connection` | 0.8% (1.1M) | **89.95** | 89.43 | **86.40** | -2.27 (-2.6%) | -16.7% | 0.999 | 1.00x | 140.4 / 1072.2 |
| `base_base_holonomy_v6` | `holonomy_v6` | `holonomy_joint_mixers` | 20.9% (28.5M) | **50.04** | 47.85 | **43.72** | -44.95 (-50.7%) | -3.6% | 0.997 | 1.23x | 139.0 / 630.7 |
| `base_base_holonomy_v6` | `holonomy_v6` | `holonomy_joint_gauge_only` | 1.4% (1.9M) | **77.30** | 76.09 | **68.19** | -20.48 (-23.1%) | -0.4% | 1.006 | 1.41x | 137.9 / 612.8 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **294.79** | 317.11 | **629.00** | — | +0.0% | 1.000 | 1.00x | 18.0 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **137.60** | 140.71 | **223.72** | -405.28 (-64.4%) | +0.0% | 1.000 | 1.00x | 18.2 / 61.0 |
| `v5_meta_ttt_base_holonomy_v6` | `holonomy_v6` | `frozen` | 0% | **91.79** | 91.38 | **88.66** | — | +0.0% | 1.000 | 1.00x | 135.5 / 0.0 |
| `v5_meta_ttt_base_holonomy_v6` | `holonomy_v6` | `meta_curvature_ttt` | 20.9% (28.5M) | **76.73** | 75.49 | **71.15** | -17.52 (-19.8%) | -2.3% | 0.999 | 0.08x | 138.3 / 630.6 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:90.2 → C2:69.1 → C4:65.3 → C6:88.5 → C8:70.6 → C10:83.5 → C12:60.7 → C14:75.0 → C15:71.3
- `curvature_only_connection`: C0:90.2 → C2:69.1 → C4:65.0 → C6:87.6 → C8:70.7 → C10:83.3 → C12:60.7 → C14:74.5 → C15:72.9
- `causal_lm_mixers`: C0:90.2 → C2:47.2 → C4:41.6 → C6:50.0 → C8:45.2 → C10:54.2 → C12:36.7 → C14:45.4 → C15:49.9
- `holonomy_joint_mixers`: C0:90.2 → C2:47.1 → C4:41.1 → C6:49.2 → C8:45.0 → C10:54.9 → C12:36.0 → C14:45.0 → C15:48.9
- `holonomy_joint_gauge_only`: C0:90.2 → C2:65.1 → C4:59.3 → C6:76.8 → C8:61.1 → C10:72.2 → C12:50.5 → C14:62.6 → C15:62.3

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_v6`)**:

- `frozen`: C0:98.1 → C2:110.1 → C4:85.2 → C6:111.5 → C8:97.1 → C10:99.0 → C12:78.7 → C14:85.3 → C15:87.2
- `curvature_only_connection`: C0:98.1 → C2:109.9 → C4:84.1 → C6:106.2 → C8:94.1 → C10:95.7 → C12:76.7 → C14:82.6 → C15:84.7
- `causal_lm_mixers`: C0:98.1 → C2:72.2 → C4:49.6 → C6:48.9 → C8:48.3 → C10:51.4 → C12:35.4 → C14:41.4 → C15:47.7
- `holonomy_joint_mixers`: C0:98.1 → C2:69.9 → C4:46.6 → C6:44.4 → C8:46.9 → C10:51.5 → C12:34.4 → C14:41.3 → C15:47.3
- `holonomy_joint_gauge_only`: C0:98.1 → C2:104.9 → C4:77.4 → C6:94.4 → C8:80.2 → C10:78.1 → C12:58.6 → C14:59.2 → C15:65.8

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_base_holonomy_v6`)**:

- `frozen`: C0:98.1 → C2:110.1 → C4:85.2 → C6:111.5 → C8:97.1 → C10:99.0 → C12:78.7 → C14:85.3 → C15:87.2
- `meta_curvature_ttt`: C0:98.1 → C2:97.4 → C4:71.6 → C6:86.9 → C8:77.1 → C10:81.5 → C12:61.7 → C14:66.1 → C15:74.8

## Suite: `ood_novel_dsl`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **4.53** | 3.80 | **3.42** | — | +0.0% | 1.000 | 1.00x | 23.4 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **2.21** | 1.78 | **1.30** | -2.12 (-62.1%) | +0.0% | 1.000 | 1.00x | 23.4 / 106.5 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **4.58** | 3.84 | **3.45** | — | +0.0% | 1.000 | 1.00x | 117.3 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **2.30** | 1.84 | **1.32** | -2.13 (-61.7%) | +3.9% | 1.000 | 1.00x | 117.0 / 379.6 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **5.29** | 4.47 | **4.11** | +0.66 (+19.2%) | -19.9% | 1.001 | 1.00x | 117.2 / 919.5 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **2.21** | 1.77 | **1.26** | -2.18 (-63.4%) | -3.3% | 1.000 | 1.17x | 116.1 / 535.0 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **3.46** | 2.85 | **2.24** | -1.20 (-34.9%) | +1.6% | 1.001 | 1.34x | 116.6 / 523.2 |
| `base_base_holonomy_v6` | `holonomy_v6` | `frozen` | 0% | **4.44** | 3.73 | **3.38** | — | +0.0% | 1.000 | 1.00x | 179.3 / 0.0 |
| `base_base_holonomy_v6` | `holonomy_v6` | `causal_lm_mixers` | 21.1% (28.8M) | **2.21** | 1.77 | **1.29** | -2.09 (-61.8%) | +3.1% | 1.002 | 1.00x | 137.4 / 471.4 |
| `base_base_holonomy_v6` | `holonomy_v6` | `curvature_only_connection` | 0.8% (1.1M) | **4.54** | 3.82 | **3.49** | +0.11 (+3.3%) | -16.9% | 1.000 | 1.00x | 139.5 / 1399.9 |
| `base_base_holonomy_v6` | `holonomy_v6` | `holonomy_joint_mixers` | 20.9% (28.5M) | **2.21** | 1.78 | **1.28** | -2.09 (-62.0%) | -0.5% | 1.003 | 1.23x | 137.9 / 634.9 |
| `base_base_holonomy_v6` | `holonomy_v6` | `holonomy_joint_gauge_only` | 1.4% (1.9M) | **3.29** | 2.71 | **2.16** | -1.22 (-36.1%) | +3.6% | 1.006 | 1.38x | 138.8 / 617.1 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **72.44** | 72.13 | **238.51** | — | +0.0% | 1.000 | 1.00x | 18.5 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **11.71** | 10.40 | **11.80** | -226.71 (-95.1%) | +0.0% | 1.000 | 1.00x | 18.2 / 59.7 |
| `v5_meta_ttt_base_holonomy_v6` | `holonomy_v6` | `frozen` | 0% | **4.44** | 3.73 | **3.38** | — | +0.0% | 1.000 | 1.00x | 138.1 / 0.0 |
| `v5_meta_ttt_base_holonomy_v6` | `holonomy_v6` | `meta_curvature_ttt` | 20.9% (28.5M) | **2.19** | 1.76 | **1.29** | -2.09 (-61.9%) | -1.6% | 1.000 | 0.80x | 138.7 / 636.7 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:76.5 → C2:4.4 → C4:3.5 → C6:3.7 → C8:3.5 → C10:3.7 → C12:2.8 → C14:3.9 → C16:2.6
- `curvature_only_connection`: C0:76.5 → C2:4.9 → C4:3.9 → C6:4.5 → C8:4.2 → C10:4.4 → C12:3.4 → C14:4.7 → C16:3.1
- `causal_lm_mixers`: C0:76.5 → C2:3.7 → C4:2.1 → C6:1.7 → C8:1.5 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.1
- `holonomy_joint_mixers`: C0:76.5 → C2:3.8 → C4:2.0 → C6:1.6 → C8:1.4 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.1
- `holonomy_joint_gauge_only`: C0:76.5 → C2:4.3 → C4:3.0 → C6:2.8 → C8:2.5 → C10:2.5 → C12:1.8 → C14:2.5 → C16:1.6

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_v6`)**:

- `frozen`: C0:71.6 → C2:4.3 → C4:3.4 → C6:3.5 → C8:3.3 → C10:3.9 → C12:2.8 → C14:3.8 → C16:2.6
- `curvature_only_connection`: C0:71.6 → C2:4.3 → C4:3.4 → C6:3.7 → C8:3.4 → C10:4.0 → C12:2.9 → C14:3.9 → C16:2.6
- `causal_lm_mixers`: C0:71.6 → C2:3.8 → C4:1.9 → C6:1.7 → C8:1.4 → C10:1.5 → C12:1.2 → C14:1.4 → C16:1.1
- `holonomy_joint_mixers`: C0:71.6 → C2:3.9 → C4:1.9 → C6:1.7 → C8:1.4 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.1
- `holonomy_joint_gauge_only`: C0:71.6 → C2:4.2 → C4:2.9 → C6:2.7 → C8:2.5 → C10:2.6 → C12:1.8 → C14:2.4 → C16:1.5

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_base_holonomy_v6`)**:

- `frozen`: C0:71.6 → C2:4.3 → C4:3.4 → C6:3.5 → C8:3.3 → C10:3.9 → C12:2.8 → C14:3.8 → C16:2.6
- `meta_curvature_ttt`: C0:71.6 → C2:3.9 → C4:1.9 → C6:1.7 → C8:1.4 → C10:1.6 → C12:1.2 → C14:1.3 → C16:1.1

## Suite: `ood_symbolic_spec`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **3.36** | 2.68 | **2.50** | — | +0.0% | 1.000 | 1.00x | 23.6 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **1.99** | 1.53 | **1.23** | -1.27 (-51.0%) | +0.0% | 1.000 | 1.00x | 23.4 / 105.7 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **3.27** | 2.63 | **2.46** | — | +0.0% | 1.000 | 1.00x | 116.8 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 22.0% (29.9M) | **2.01** | 1.56 | **1.26** | -1.20 (-48.7%) | +3.9% | 0.998 | 1.00x | 117.1 / 379.5 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **3.66** | 2.97 | **2.83** | +0.37 (+15.1%) | -22.4% | 1.001 | 1.00x | 116.6 / 918.9 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.6% (29.3M) | **2.02** | 1.57 | **1.25** | -1.21 (-49.1%) | -2.6% | 0.999 | 1.31x | 116.4 / 529.0 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.0% (2.8M) | **2.62** | 2.07 | **1.77** | -0.69 (-28.0%) | +2.2% | 1.000 | 1.47x | 116.2 / 517.6 |
| `base_base_holonomy_v6` | `holonomy_v6` | `frozen` | 0% | **2.88** | 2.29 | **2.16** | — | +0.0% | 1.000 | 1.00x | 183.5 / 0.0 |
| `base_base_holonomy_v6` | `holonomy_v6` | `causal_lm_mixers` | 21.1% (28.8M) | **1.96** | 1.52 | **1.24** | -0.92 (-42.6%) | +2.9% | 1.006 | 1.00x | 138.2 / 466.2 |
| `base_base_holonomy_v6` | `holonomy_v6` | `curvature_only_connection` | 0.8% (1.1M) | **2.91** | 2.32 | **2.19** | +0.04 (+1.7%) | -19.3% | 1.001 | 1.00x | 138.2 / 1435.5 |
| `base_base_holonomy_v6` | `holonomy_v6` | `holonomy_joint_mixers` | 20.9% (28.5M) | **1.97** | 1.53 | **1.24** | -0.92 (-42.5%) | -1.8% | 1.007 | 1.35x | 138.6 / 626.2 |
| `base_base_holonomy_v6` | `holonomy_v6` | `holonomy_joint_gauge_only` | 1.4% (1.9M) | **2.37** | 1.86 | **1.62** | -0.54 (-24.9%) | +2.6% | 1.005 | 1.46x | 138.3 / 614.9 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **64.74** | 62.92 | **249.05** | — | +0.0% | 1.000 | 1.00x | 18.1 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **16.43** | 14.56 | **25.82** | -223.23 (-89.6%) | +0.0% | 1.000 | 1.00x | 18.2 / 59.6 |
| `v5_meta_ttt_base_holonomy_v6` | `holonomy_v6` | `frozen` | 0% | **2.88** | 2.29 | **2.16** | — | +0.0% | 1.000 | 1.00x | 136.1 / 0.0 |
| `v5_meta_ttt_base_holonomy_v6` | `holonomy_v6` | `meta_curvature_ttt` | 20.9% (28.5M) | **2.05** | 1.60 | **1.33** | -0.83 (-38.4%) | -2.0% | 1.000 | 0.71x | 138.3 / 629.1 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:84.3 → C2:2.7 → C4:2.4 → C6:2.4 → C8:2.3 → C10:2.5 → C12:2.6 → C14:2.6 → C15:2.3
- `curvature_only_connection`: C0:84.3 → C2:2.9 → C4:2.6 → C6:2.7 → C8:2.6 → C10:2.9 → C12:3.0 → C14:3.0 → C15:2.7
- `causal_lm_mixers`: C0:84.3 → C2:2.2 → C4:1.5 → C6:1.4 → C8:1.3 → C10:1.4 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_mixers`: C0:84.3 → C2:2.1 → C4:1.5 → C6:1.4 → C8:1.3 → C10:1.3 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_gauge_only`: C0:84.3 → C2:2.6 → C4:2.0 → C6:1.9 → C8:1.8 → C10:1.8 → C12:1.9 → C14:1.8 → C15:1.5

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_v6`)**:

- `frozen`: C0:84.9 → C2:2.1 → C4:2.1 → C6:2.0 → C8:2.2 → C10:2.1 → C12:2.3 → C14:2.2 → C15:2.0
- `curvature_only_connection`: C0:84.9 → C2:2.2 → C4:2.1 → C6:2.0 → C8:2.2 → C10:2.2 → C12:2.4 → C14:2.2 → C15:2.1
- `causal_lm_mixers`: C0:84.9 → C2:2.0 → C4:1.5 → C6:1.4 → C8:1.3 → C10:1.2 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_mixers`: C0:84.9 → C2:1.9 → C4:1.5 → C6:1.4 → C8:1.3 → C10:1.2 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_gauge_only`: C0:84.9 → C2:2.1 → C4:1.8 → C6:1.7 → C8:1.7 → C10:1.6 → C12:1.7 → C14:1.6 → C15:1.5

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_base_holonomy_v6`)**:

- `frozen`: C0:84.9 → C2:2.1 → C4:2.1 → C6:2.0 → C8:2.2 → C10:2.1 → C12:2.3 → C14:2.2 → C15:2.0
- `meta_curvature_ttt`: C0:84.9 → C2:1.8 → C4:1.7 → C6:1.4 → C8:1.5 → C10:1.4 → C12:1.3 → C14:1.3 → C15:1.2

## Suite: Non-Stationary Regime Shift (`Clean Prose C0-3 → Corrupt Burst C4-5 → Clean Python Recovery C6-11`)

| Run | Mode | Phase A Clean PPL (κ / LR×) | Phase B Corrupt PPL (κ / LR× / Shield) | C6 Immediate Recovery | Phase C Mean PPL (κ / LR×) | Gen-Norm Ret. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `frozen` | 4.31 (`0.0000` / `1.00x`) | 16662.8 (`0.0000` / `1.00x` / `0/2`) | **11.66** | **2.30** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_deltanet_hybrid` | `causal_lm_mixers` | 3.23 (`0.0000` / `1.00x`) | 18677.7 (`0.0000` / `1.00x` / `0/2`) | **12.91** | **1.78** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `frozen` | 4.27 (`0.0851` / `1.00x`) | 18047.5 (`0.1160` / `1.00x` / `0/2`) | **11.16** | **2.28** (`0.0862` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `causal_lm_mixers` | 3.35 (`0.1005` / `1.00x`) | 15481.6 (`0.1420` / `1.00x` / `0/2`) | **14.23** | **1.83** (`0.1180` / `1.00x`) | 0.999 |
| `base_base_holonomy_full` | `curvature_only_connection` | 4.37 (`0.0541` / `1.00x`) | 17053.1 (`0.0803` / `1.00x` / `0/2`) | **11.04** | **2.30** (`0.0657` / `1.00x`) | 1.002 |
| `base_base_holonomy_full` | `holonomy_joint_mixers` | 3.36 (`0.0819` / `0.93x`) | 21406.2 (`0.1051` / `0.00x` / `2/2`) | **11.83** | **1.71** (`0.0887` / `1.44x`) | 0.999 |
| `base_base_holonomy_full` | `holonomy_joint_gauge_only` | 4.08 (`0.0791` / `0.72x`) | 18616.4 (`0.1120` / `0.00x` / `2/2`) | **11.25** | **2.01** (`0.1001` / `1.46x`) | 1.001 |
| `base_base_holonomy_v6` | `frozen` | 3.77 (`0.0717` / `1.00x`) | 17224.9 (`0.1129` / `1.00x` / `0/2`) | **10.10** | **2.00** (`0.0617` / `1.00x`) | 1.000 |
| `base_base_holonomy_v6` | `causal_lm_mixers` | 3.12 (`0.0852` / `1.00x`) | 16090.3 (`0.1254` / `1.00x` / `0/2`) | **11.59** | **1.70** (`0.0933` / `1.00x`) | 0.997 |
| `base_base_holonomy_v6` | `curvature_only_connection` | 3.80 (`0.0533` / `1.00x`) | 16864.7 (`0.0822` / `1.00x` / `0/2`) | **9.85** | **2.05** (`0.0526` / `1.00x`) | 0.999 |
| `base_base_holonomy_v6` | `holonomy_joint_mixers` | 3.16 (`0.0758` / `0.66x`) | 21025.3 (`0.1110` / `0.00x` / `2/2`) | **10.34** | **1.66** (`0.0630` / `1.12x`) | 1.000 |
| `base_base_holonomy_v6` | `holonomy_joint_gauge_only` | 3.65 (`0.0721` / `0.62x`) | 18339.7 (`0.1178` / `0.00x` / `2/2`) | **10.20** | **1.85** (`0.0725` / `1.28x`) | 1.003 |
| `base_base_llama_rope` | `frozen` | 4.95 (`0.0000` / `1.00x`) | 21744.3 (`0.0000` / `1.00x` / `0/2`) | **227.49** | **153.17** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_llama_rope` | `causal_lm_mixers` | 4.00 (`0.0000` / `1.00x`) | 30743.1 (`0.0000` / `1.00x` / `0/2`) | **552.94** | **52.66** (`0.0000` / `1.00x`) | 1.000 |
| `v5_meta_ttt_base_holonomy_v6` | `frozen` | 3.77 (`0.0717` / `1.00x`) | 17224.9 (`0.1129` / `1.00x` / `0/2`) | **10.10** | **2.00** (`0.0617` / `1.00x`) | 1.000 |
| `v5_meta_ttt_base_holonomy_v6` | `meta_curvature_ttt` | 3.37 (`0.0814` / `0.34x`) | 22121.2 (`0.1189` / `0.00x` / `2/2`) | **10.36** | **1.62** (`0.0652` / `0.78x`) | 0.998 |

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
- **`causal_lm_mixers`** | Keyword Hits: **2/6** (`['gauge_bind', 'flux_emit']`) | κ: `0.11749 → 0.12284`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='routes_and_spaces', aux='latency_err')
    flux_emit(bound.frame_id, checksum=rotated.crc_hex)
    flux_emit(bound.frame_id, checksum=rotated.crc_hex)
    bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='routes_and_sp
```
- **`holonomy_joint_mixers`** | Keyword Hits: **2/6** (`['gauge_bind', 'flux_emit']`) | κ: `0.10098 → 0.09704`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='routes_and_spaces', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='ALERT_04', code=ERR_GAUGE_NORM, frame_id=bound.frame_id, checksum=rotated.crc_hex)
    rotated = bound.par
```
- **`holonomy_joint_gauge_only`** | Keyword Hits: **1/6** (`['HolonResult']`) | κ: `0.09738 → 0.09637`
```python
return HolonResult(status='OK_GARIPT', frame_id=bound.frame_id)
def kernel_stage_05(frame_ctx, raw_packet):
    """Stage 05: transport parity_err and packet_flux along SPIN4_RIGHT fiber."""
    return HolonResult(status='OK_GARIPT', frame_id=bound.frame_id)
def kernel_stage_05(frame_ctx, raw_packet):
    """Stage 05:
```

### `base_base_holonomy_v6` (`holonomy_v6`)
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.06103 → 0.06103`
```python
return (process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call
```
- **`causal_lm_mixers`** | Keyword Hits: **4/6** (`['gauge_bind', 'flux_emit', 'HolonResult', 'OK_GAUGE']`) | κ: `0.07634 → 0.08099`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='queue_depth', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='ALERT_04', code=ERR_GAUGE_NORM, value=score)
        return HolonResult(status='OK_GAUGE', frame_id=bound.frame_id, checks
```
- **`holonomy_joint_mixers`** | Keyword Hits: **4/6** (`['gauge_bind', 'flux_emit', 'HolonResult', 'OK_GAUGE']`) | κ: `0.07288 → 0.07447`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='queue_depth', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='ALERT_04', code=ERR_GAUGE_NORM, value=score)
        return HolonResult(status='OK_GAUGE', frame_id=bound.frame_id, checks
```
- **`holonomy_joint_gauge_only`** | Keyword Hits: **3/6** (`['gauge_bind', 'HolonResult', 'OK_GAUGE']`) | κ: `0.07347 → 0.07598`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04_OK', type=True)
    return HolonResult(status='OK_GAUGE', frame_id=bound.frame_id, checksum=rotated.crc_hex)

@holon_kernel(fiber='SPIN4_RIGHT', order=3, shard_id=05)
def kernel_stage_05(frame_ctx, raw_packet):
    """Stage 05: transport parity_
```

### `base_base_llama_rope` (`llama_rope`)
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python

```
- **`causal_lm_mixers`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python

```

### `v5_meta_ttt_base_holonomy_v6` (`holonomy_v6`)
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.06103 → 0.06103`
```python
return (process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call(process.call
```
- **`meta_curvature_ttt`** | Keyword Hits: **3/6** (`['gauge_bind', 'flux_emit', 'HolonResult']`) | κ: `0.06333 → 0.06350`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='queue_depth', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='ALERT_04', code=ERR_GAUGE_NORM, value=bound.curvature)
        return HolonResult(status=ERR_GAUGE_NORM, frame_id
```

## V5 Bi-Level `MetaGaugePlasticity` Learned Controller Summary

- **`v5_meta_ttt_base_holonomy_v6`**: `235` meta-params across `31` Layer×Role groups | learned `w_wilson = 0.0569` | learned `anchor_rho = 0.9706`
  - ID Role Gates (`|z|=0, ce=3.1`): `{'gauge_connection': 0.188, 'gauge_gates': 0.257, 'mixer_io': 0.227, 'recurrent_core': 0.177}`
  - OOD-DSL Role Gates (`|z|=2.2, ce=1.5`): `{'gauge_connection': 0.088, 'gauge_gates': 0.126, 'mixer_io': 0.099, 'recurrent_core': 0.084}`
  - OOD-Prose Role Gates (`|z|=1.8, ce=4.3`): `{'gauge_connection': 0.081, 'gauge_gates': 0.085, 'mixer_io': 0.081, 'recurrent_core': 0.08}`
  - Learned V6 Role Momenta (`β`): `{'gauge_connection': 0.4312, 'gauge_gates': 0.4217, 'mixer_io': 0.4139, 'recurrent_core': 0.4329}`
  - Learned V6 Friston Shield: `entropy_frac=0.5293`, `slope=1.951`
  - Learned Per-Role Step Sizes (`η`): `{'gauge_connection': {'mean_eta': 0.000314, 'min_eta': 0.00024, 'max_eta': 0.00054, 'n_groups': 9}, 'gauge_gates': {'mean_eta': 0.000331, 'min_eta': 0.000236, 'max_eta': 0.000621, 'n_groups': 9}, 'mixer_io': {'mean_eta': 0.00031, 'min_eta': 0.000235, 'max_eta': 0.000437, 'n_groups': 12}, 'recurrent_core': {'mean_eta': 0.000238, 'min_eta': 0.000238, 'max_eta': 0.000238, 'n_groups': 1}}`


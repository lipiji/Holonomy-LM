# Holonomy-LM V4-Phase 1: Curvature-Driven Online Test-Time Gauge Training (`Curvature-TTT`) Report

- **Device**: `cuda:0` | **bf16**: `True` | **Window**: `256` tokens | **Base LR**: `0.0002` | **Inner Steps**: `1`
- **Strict Zero-Leakage Protocol**: Every chunk $c$ is evaluated FIRST under $\theta_c$ (including cross-boundary token $t_0$) BEFORE updating $\theta_c \to \theta_{c+1}$ on already-observed chunk $c$. Base weights $\theta_0$ are restored bit-identically between documents.

## Suite: `val_stream_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_medium_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **16.36** | 16.50 | **17.36** | — | +0.0% | 1.000 | 1.00x | 69.1 / 0.0 |
| `base_medium_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 25.4% (87.0M) | **16.70** | 16.87 | **17.50** | +0.13 (+0.8%) | +0.0% | 1.000 | 1.00x | 39.1 / 182.1 |
| `base_medium_holonomy_full` | `holonomy_full` | `frozen` | 0% | **16.37** | 16.49 | **17.49** | — | +0.0% | 1.000 | 1.00x | 165.6 / 0.0 |
| `base_medium_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 27.7% (95.0M) | **16.67** | 16.81 | **17.69** | +0.19 (+1.1%) | +4.5% | 1.001 | 1.00x | 166.8 / 557.4 |
| `base_medium_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.3% (4.6M) | **16.41** | 16.53 | **17.55** | +0.06 (+0.3%) | -19.7% | 1.001 | 1.00x | 167.0 / 1312.3 |
| `base_medium_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 27.3% (93.7M) | **16.43** | 16.55 | **17.48** | -0.01 (-0.1%) | -0.4% | 1.001 | 0.82x | 166.4 / 775.4 |
| `base_medium_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.3% (7.9M) | **16.34** | 16.45 | **17.46** | -0.04 (-0.2%) | -1.4% | 1.000 | 0.79x | 165.7 / 742.6 |
| `base_medium_llama_rope` | `llama_rope` | `frozen` | 0% | **83.63** | 93.74 | **244.89** | — | +0.0% | 1.000 | 1.00x | 30.2 / 0.0 |
| `base_medium_llama_rope` | `llama_rope` | `causal_lm_mixers` | 24.4% (83.9M) | **33.30** | 35.11 | **43.00** | -201.89 (-82.4%) | +0.0% | 1.000 | 1.00x | 29.9 / 104.1 |
| `v5_meta_ttt_medium_holonomy_full` | `holonomy_full` | `frozen` | 0% | **16.37** | 16.49 | **17.49** | — | +0.0% | 1.000 | 1.00x | 168.9 / 0.0 |
| `v5_meta_ttt_medium_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 27.3% (93.7M) | **16.28** | 16.39 | **17.33** | -0.17 (-0.9%) | -1.6% | 1.001 | 0.28x | 169.9 / 791.0 |

**Chunk-by-Chunk PPL Trajectory (`base_medium_holonomy_full`)**:

- `frozen`: C0:14.7 → C2:16.7 → C4:12.9 → C6:18.4 → C8:21.5 → C10:16.6 → C12:12.2 → C14:20.3 → C15:27.8
- `curvature_only_connection`: C0:14.7 → C2:16.7 → C4:12.9 → C6:18.4 → C8:21.6 → C10:16.7 → C12:12.2 → C14:20.3 → C15:27.9
- `causal_lm_mixers`: C0:14.7 → C2:17.4 → C4:13.8 → C6:19.3 → C8:21.8 → C10:16.8 → C12:12.2 → C14:20.2 → C15:28.5
- `holonomy_joint_mixers`: C0:14.7 → C2:17.2 → C4:13.4 → C6:18.8 → C8:21.6 → C10:16.5 → C12:12.1 → C14:20.1 → C15:28.2
- `holonomy_joint_gauge_only`: C0:14.7 → C2:16.7 → C4:12.9 → C6:18.4 → C8:21.6 → C10:16.6 → C12:12.1 → C14:20.2 → C15:27.8

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_medium_holonomy_full`)**:

- `frozen`: C0:14.7 → C2:16.7 → C4:12.9 → C6:18.4 → C8:21.5 → C10:16.6 → C12:12.2 → C14:20.3 → C15:27.8
- `meta_curvature_ttt`: C0:14.7 → C2:16.8 → C4:13.2 → C6:18.6 → C8:21.2 → C10:16.2 → C12:12.1 → C14:20.2 → C15:27.7

## Suite: `val_stream_L8192`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_medium_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **13.76** | 13.84 | **17.08** | — | +0.0% | 1.000 | 1.00x | 39.2 / 0.0 |
| `base_medium_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 25.4% (87.0M) | **14.19** | 14.28 | **17.74** | +0.66 (+3.9%) | +0.0% | 1.000 | 1.00x | 39.5 / 186.3 |
| `base_medium_holonomy_full` | `holonomy_full` | `frozen` | 0% | **13.78** | 13.85 | **17.07** | — | +0.0% | 1.000 | 1.00x | 162.6 / 0.0 |
| `base_medium_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 27.7% (95.0M) | **14.23** | 14.31 | **17.76** | +0.69 (+4.0%) | +2.5% | 1.001 | 1.00x | 167.2 / 576.0 |
| `base_medium_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.3% (4.6M) | **13.81** | 13.88 | **17.12** | +0.05 (+0.3%) | -19.5% | 1.000 | 1.00x | 167.9 / 1314.8 |
| `base_medium_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 27.3% (93.7M) | **14.00** | 14.07 | **17.51** | +0.44 (+2.6%) | -0.8% | 1.000 | 0.80x | 167.3 / 802.7 |
| `base_medium_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.3% (7.9M) | **13.76** | 13.83 | **17.05** | -0.01 (-0.1%) | -1.4% | 1.000 | 0.76x | 167.4 / 775.3 |
| `base_medium_llama_rope` | `llama_rope` | `frozen` | 0% | **148.68** | 161.04 | **387.02** | — | +0.0% | 1.000 | 1.00x | 32.3 / 0.0 |
| `base_medium_llama_rope` | `llama_rope` | `causal_lm_mixers` | 24.4% (83.9M) | **24.89** | 25.45 | **28.40** | -358.62 (-92.7%) | +0.0% | 1.000 | 1.00x | 32.9 / 123.8 |
| `v5_meta_ttt_medium_holonomy_full` | `holonomy_full` | `frozen` | 0% | **13.78** | 13.85 | **17.07** | — | +0.0% | 1.000 | 1.00x | 165.9 / 0.0 |
| `v5_meta_ttt_medium_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 27.3% (93.7M) | **13.76** | 13.83 | **17.09** | +0.02 (+0.1%) | -1.8% | 1.000 | 0.26x | 166.8 / 811.5 |

**Chunk-by-Chunk PPL Trajectory (`base_medium_holonomy_full`)**:

- `frozen`: C0:11.9 → C4:16.1 → C8:11.9 → C12:9.7 → C16:13.1 → C20:16.6 → C24:18.4 → C28:13.6 → C31:19.2
- `curvature_only_connection`: C0:11.9 → C4:16.1 → C8:11.9 → C12:9.8 → C16:13.2 → C20:16.7 → C24:18.4 → C28:13.7 → C31:19.2
- `causal_lm_mixers`: C0:11.9 → C4:16.7 → C8:11.9 → C12:10.0 → C16:13.9 → C20:17.9 → C24:18.9 → C28:14.0 → C31:19.8
- `holonomy_joint_mixers`: C0:11.9 → C4:16.4 → C8:11.8 → C12:9.8 → C16:13.5 → C20:17.5 → C24:18.7 → C28:13.9 → C31:19.6
- `holonomy_joint_gauge_only`: C0:11.9 → C4:16.0 → C8:11.9 → C12:9.7 → C16:13.1 → C20:16.6 → C24:18.4 → C28:13.6 → C31:19.2

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_medium_holonomy_full`)**:

- `frozen`: C0:11.9 → C4:16.1 → C8:11.9 → C12:9.7 → C16:13.1 → C20:16.6 → C24:18.4 → C28:13.6 → C31:19.2
- `meta_curvature_ttt`: C0:11.9 → C4:16.3 → C8:11.7 → C12:9.7 → C16:12.9 → C20:16.9 → C24:18.4 → C28:13.6 → C31:19.1

## Suite: `wikitext103_ood_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_medium_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **54.47** | 53.72 | **54.25** | — | +0.0% | 1.000 | 1.00x | 38.5 / 0.0 |
| `base_medium_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 25.4% (87.0M) | **36.15** | 34.69 | **33.37** | -20.88 (-38.5%) | +0.0% | 1.000 | 1.00x | 39.3 / 179.8 |
| `base_medium_holonomy_full` | `holonomy_full` | `frozen` | 0% | **53.30** | 52.52 | **52.13** | — | +0.0% | 1.000 | 1.00x | 166.1 / 0.0 |
| `base_medium_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 27.7% (95.0M) | **37.54** | 36.15 | **35.21** | -16.92 (-32.5%) | +3.5% | 1.000 | 1.00x | 168.0 / 559.4 |
| `base_medium_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.3% (4.6M) | **53.27** | 52.49 | **52.09** | -0.04 (-0.1%) | -18.8% | 1.001 | 1.00x | 166.8 / 1318.6 |
| `base_medium_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 27.3% (93.7M) | **37.46** | 36.06 | **34.78** | -17.35 (-33.3%) | -1.4% | 1.000 | 1.26x | 166.6 / 779.8 |
| `base_medium_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.3% (7.9M) | **47.94** | 46.91 | **45.44** | -6.69 (-12.8%) | -0.9% | 1.000 | 1.33x | 166.3 / 750.2 |
| `base_medium_llama_rope` | `llama_rope` | `frozen` | 0% | **225.56** | 243.58 | **514.21** | — | +0.0% | 1.000 | 1.00x | 29.9 / 0.0 |
| `base_medium_llama_rope` | `llama_rope` | `causal_lm_mixers` | 24.4% (83.9M) | **74.51** | 74.76 | **93.14** | -421.07 (-81.9%) | +0.0% | 1.000 | 1.00x | 30.1 / 104.3 |
| `v5_meta_ttt_medium_holonomy_full` | `holonomy_full` | `frozen` | 0% | **53.30** | 52.52 | **52.13** | — | +0.0% | 1.000 | 1.00x | 165.2 / 0.0 |
| `v5_meta_ttt_medium_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 27.3% (93.7M) | **41.88** | 40.62 | **39.54** | -12.59 (-24.2%) | -1.8% | 1.000 | 0.17x | 166.7 / 778.6 |

**Chunk-by-Chunk PPL Trajectory (`base_medium_holonomy_full`)**:

- `frozen`: C0:66.5 → C2:55.4 → C4:47.3 → C6:63.0 → C8:51.1 → C10:58.7 → C12:46.2 → C14:49.4 → C15:49.0
- `curvature_only_connection`: C0:66.5 → C2:55.3 → C4:47.3 → C6:62.8 → C8:51.1 → C10:58.7 → C12:46.3 → C14:49.2 → C15:49.3
- `causal_lm_mixers`: C0:66.5 → C2:40.0 → C4:31.1 → C6:36.5 → C8:36.1 → C10:41.2 → C12:29.3 → C14:33.0 → C15:35.8
- `holonomy_joint_mixers`: C0:66.5 → C2:41.1 → C4:30.9 → C6:36.0 → C8:35.2 → C10:41.0 → C12:29.4 → C14:31.5 → C15:34.9
- `holonomy_joint_gauge_only`: C0:66.5 → C2:52.2 → C4:43.0 → C6:54.1 → C8:44.5 → C10:51.0 → C12:39.1 → C14:42.4 → C15:44.1

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_medium_holonomy_full`)**:

- `frozen`: C0:66.5 → C2:55.4 → C4:47.3 → C6:63.0 → C8:51.1 → C10:58.7 → C12:46.2 → C14:49.4 → C15:49.0
- `meta_curvature_ttt`: C0:66.5 → C2:46.2 → C4:37.4 → C6:43.0 → C8:37.7 → C10:45.9 → C12:33.0 → C14:38.5 → C15:38.8

## Suite: `ood_novel_dsl`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_medium_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **4.22** | 3.54 | **3.24** | — | +0.0% | 1.000 | 1.00x | 42.0 / 0.0 |
| `base_medium_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 25.4% (87.0M) | **1.99** | 1.60 | **1.20** | -2.03 (-62.8%) | +0.0% | 1.000 | 1.00x | 38.9 / 180.5 |
| `base_medium_holonomy_full` | `holonomy_full` | `frozen` | 0% | **4.71** | 3.99 | **3.63** | — | +0.0% | 1.000 | 1.00x | 209.9 / 0.0 |
| `base_medium_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 27.7% (95.0M) | **2.02** | 1.62 | **1.19** | -2.43 (-67.1%) | +3.7% | 1.002 | 1.00x | 167.1 / 562.8 |
| `base_medium_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.3% (4.6M) | **5.12** | 4.35 | **4.01** | +0.38 (+10.6%) | -19.9% | 1.001 | 1.00x | 170.7 / 1676.1 |
| `base_medium_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 27.3% (93.7M) | **2.04** | 1.64 | **1.22** | -2.41 (-66.5%) | -1.6% | 1.001 | 0.97x | 171.3 / 802.9 |
| `base_medium_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.3% (7.9M) | **3.22** | 2.66 | **2.01** | -1.62 (-44.6%) | +3.4% | 1.001 | 1.03x | 169.1 / 760.4 |
| `base_medium_llama_rope` | `llama_rope` | `frozen` | 0% | **49.85** | 49.12 | **156.38** | — | +0.0% | 1.000 | 1.00x | 29.7 / 0.0 |
| `base_medium_llama_rope` | `llama_rope` | `causal_lm_mixers` | 24.4% (83.9M) | **3.48** | 2.90 | **2.28** | -154.10 (-98.5%) | +0.0% | 1.000 | 1.00x | 30.1 / 104.5 |
| `v5_meta_ttt_medium_holonomy_full` | `holonomy_full` | `frozen` | 0% | **4.71** | 3.99 | **3.63** | — | +0.0% | 1.000 | 1.00x | 166.0 / 0.0 |
| `v5_meta_ttt_medium_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 27.3% (93.7M) | **2.25** | 1.82 | **1.40** | -2.23 (-61.4%) | -1.5% | 1.001 | 0.22x | 166.2 / 779.9 |

**Chunk-by-Chunk PPL Trajectory (`base_medium_holonomy_full`)**:

- `frozen`: C0:68.0 → C2:4.3 → C4:3.6 → C6:3.4 → C8:3.8 → C10:4.1 → C12:3.0 → C14:3.8 → C16:2.9
- `curvature_only_connection`: C0:68.0 → C2:4.6 → C4:4.0 → C6:3.9 → C8:4.2 → C10:4.6 → C12:3.3 → C14:4.2 → C16:3.1
- `causal_lm_mixers`: C0:68.0 → C2:3.2 → C4:1.8 → C6:1.4 → C8:1.3 → C10:1.3 → C12:1.1 → C14:1.2 → C16:1.1
- `holonomy_joint_mixers`: C0:68.0 → C2:3.0 → C4:1.8 → C6:1.5 → C8:1.3 → C10:1.4 → C12:1.2 → C14:1.2 → C16:1.1
- `holonomy_joint_gauge_only`: C0:68.0 → C2:4.1 → C4:3.1 → C6:2.6 → C8:2.5 → C10:2.5 → C12:1.7 → C14:2.1 → C16:1.5

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_medium_holonomy_full`)**:

- `frozen`: C0:68.0 → C2:4.3 → C4:3.6 → C6:3.4 → C8:3.8 → C10:4.1 → C12:3.0 → C14:3.8 → C16:2.9
- `meta_curvature_ttt`: C0:68.0 → C2:3.5 → C4:1.9 → C6:1.6 → C8:1.5 → C10:1.6 → C12:1.3 → C14:1.4 → C16:1.2

## Suite: `ood_symbolic_spec`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_medium_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **2.49** | 1.99 | **1.86** | — | +0.0% | 1.000 | 1.00x | 41.2 / 0.0 |
| `base_medium_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 25.4% (87.0M) | **1.84** | 1.44 | **1.17** | -0.69 (-36.9%) | +0.0% | 1.000 | 1.00x | 38.8 / 177.4 |
| `base_medium_holonomy_full` | `holonomy_full` | `frozen` | 0% | **2.58** | 2.05 | **1.91** | — | +0.0% | 1.000 | 1.00x | 211.1 / 0.0 |
| `base_medium_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 27.7% (95.0M) | **1.80** | 1.39 | **1.15** | -0.76 (-39.9%) | +4.1% | 1.001 | 1.00x | 166.7 / 564.1 |
| `base_medium_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.3% (4.6M) | **2.70** | 2.15 | **2.03** | +0.12 (+6.4%) | -22.1% | 1.001 | 1.00x | 169.1 / 1702.3 |
| `base_medium_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 27.3% (93.7M) | **1.80** | 1.40 | **1.16** | -0.75 (-39.2%) | -4.3% | 1.000 | 1.20x | 169.1 / 791.1 |
| `base_medium_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 2.3% (7.9M) | **2.23** | 1.75 | **1.51** | -0.39 (-20.7%) | +1.4% | 1.001 | 1.18x | 167.9 / 750.7 |
| `base_medium_llama_rope` | `llama_rope` | `frozen` | 0% | **44.16** | 42.54 | **186.03** | — | +0.0% | 1.000 | 1.00x | 29.7 / 0.0 |
| `base_medium_llama_rope` | `llama_rope` | `causal_lm_mixers` | 24.4% (83.9M) | **3.99** | 3.27 | **3.07** | -182.96 (-98.4%) | +0.0% | 1.000 | 1.00x | 30.2 / 104.4 |
| `v5_meta_ttt_medium_holonomy_full` | `holonomy_full` | `frozen` | 0% | **2.58** | 2.05 | **1.91** | — | +0.0% | 1.000 | 1.00x | 164.8 / 0.0 |
| `v5_meta_ttt_medium_holonomy_full` | `holonomy_full` | `meta_curvature_ttt` | 27.3% (93.7M) | **1.95** | 1.52 | **1.33** | -0.58 (-30.3%) | -2.0% | 1.000 | 0.18x | 166.4 / 788.6 |

**Chunk-by-Chunk PPL Trajectory (`base_medium_holonomy_full`)**:

- `frozen`: C0:79.4 → C2:2.0 → C4:1.9 → C6:1.9 → C8:1.9 → C10:1.8 → C12:2.1 → C14:2.0 → C15:1.7
- `curvature_only_connection`: C0:79.4 → C2:2.0 → C4:2.0 → C6:2.0 → C8:2.0 → C10:1.9 → C12:2.2 → C14:2.1 → C15:1.8
- `causal_lm_mixers`: C0:79.4 → C2:1.8 → C4:1.4 → C6:1.3 → C8:1.2 → C10:1.1 → C12:1.1 → C14:1.1 → C15:1.1
- `holonomy_joint_mixers`: C0:79.4 → C2:1.7 → C4:1.4 → C6:1.3 → C8:1.2 → C10:1.2 → C12:1.2 → C14:1.1 → C15:1.1
- `holonomy_joint_gauge_only`: C0:79.4 → C2:1.9 → C4:1.8 → C6:1.7 → C8:1.6 → C10:1.5 → C12:1.6 → C14:1.5 → C15:1.4

**Chunk-by-Chunk PPL Trajectory (`v5_meta_ttt_medium_holonomy_full`)**:

- `frozen`: C0:79.4 → C2:2.0 → C4:1.9 → C6:1.9 → C8:1.9 → C10:1.8 → C12:2.1 → C14:2.0 → C15:1.7
- `meta_curvature_ttt`: C0:79.4 → C2:1.7 → C4:1.5 → C6:1.4 → C8:1.4 → C10:1.3 → C12:1.4 → C14:1.4 → C15:1.2

## Suite: Non-Stationary Regime Shift (`Clean Prose C0-3 → Corrupt Burst C4-5 → Clean Python Recovery C6-11`)

| Run | Mode | Phase A Clean PPL (κ / LR×) | Phase B Corrupt PPL (κ / LR× / Shield) | C6 Immediate Recovery | Phase C Mean PPL (κ / LR×) | Gen-Norm Ret. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `base_medium_deltanet_hybrid` | `frozen` | 3.15 (`0.0000` / `1.00x`) | 16203.6 (`0.0000` / `1.00x` / `0/2`) | **10.18** | **2.12** (`0.0000` / `1.00x`) | 1.000 |
| `base_medium_deltanet_hybrid` | `causal_lm_mixers` | 2.89 (`0.0000` / `1.00x`) | 11739.6 (`0.0000` / `1.00x` / `0/2`) | **12.56** | **1.68** (`0.0000` / `1.00x`) | 1.000 |
| `base_medium_holonomy_full` | `frozen` | 3.14 (`0.0985` / `1.00x`) | 14897.9 (`0.1231` / `1.00x` / `0/2`) | **10.44** | **2.36** (`0.0805` / `1.00x`) | 1.000 |
| `base_medium_holonomy_full` | `causal_lm_mixers` | 2.88 (`0.1041` / `1.00x`) | 10043.5 (`0.1499` / `1.00x` / `0/2`) | **13.69** | **1.75** (`0.1073` / `1.00x`) | 1.001 |
| `base_medium_holonomy_full` | `curvature_only_connection` | 3.18 (`0.0691` / `1.00x`) | 14638.6 (`0.0990` / `1.00x` / `0/2`) | **10.22** | **2.34** (`0.0643` / `1.00x`) | 1.001 |
| `base_medium_holonomy_full` | `holonomy_joint_mixers` | 2.93 (`0.0931` / `1.11x`) | 13807.7 (`0.1214` / `0.00x` / `2/2`) | **11.15** | **1.64** (`0.0858` / `1.15x`) | 1.000 |
| `base_medium_holonomy_full` | `holonomy_joint_gauge_only` | 3.04 (`0.0928` / `1.07x`) | 14639.8 (`0.1205` / `0.00x` / `2/2`) | **10.23** | **1.93** (`0.0945` / `1.25x`) | 1.000 |
| `base_medium_llama_rope` | `frozen` | 3.41 (`0.0000` / `1.00x`) | 18778.4 (`0.0000` / `1.00x` / `0/2`) | **290.91** | **174.83** (`0.0000` / `1.00x`) | 1.000 |
| `base_medium_llama_rope` | `causal_lm_mixers` | 3.35 (`0.0000` / `1.00x`) | 14446.8 (`0.0000` / `1.00x` / `0/2`) | **591.19** | **18.08** (`0.0000` / `1.00x`) | 1.000 |
| `v5_meta_ttt_medium_holonomy_full` | `frozen` | 3.14 (`0.0985` / `1.00x`) | 14897.9 (`0.1231` / `1.00x` / `0/2`) | **10.44** | **2.36** (`0.0805` / `1.00x`) | 1.000 |
| `v5_meta_ttt_medium_holonomy_full` | `meta_curvature_ttt` | 2.96 (`0.0939` / `0.26x`) | 14339.2 (`0.1163` / `0.00x` / `2/2`) | **10.32** | **1.72** (`0.0853` / `0.25x`) | 1.000 |

## Suite: Qualitative Unseen-DSL Online Adaptation (`adapt_prefix_and_generate`)

Expected DSL contract symbols: `gauge_bind`, `SLOT_05`, `flux_emit`, `HolonResult`, `parallel_transport`, `OK_GAUGE`.

### `base_medium_deltanet_hybrid` (`deltanet_hybrid`)
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python
# all_bytes = raw_packet['packet']
    if raw_packet == '0':
        return 1
    elif raw_packet == '1':
        return 1
    else:
        return 0

    # all_bytes = raw_packet['packet']
    if raw_packet == '0':
        return 1
```
- **`causal_lm_mixers`** | Keyword Hits: **4/6** (`['gauge_bind', 'flux_emit', 'HolonResult', 'OK_GAUGE']`) | κ: `0.00000 → 0.00000`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='latency_us', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='STAGE_04_OK', code='OK_GAUGE', value=score)
        return HolonResult(status='OK_GAUGE', frame_id=bound.frame_id, checksum
```

### `base_medium_holonomy_full` (`holonomy_full`)
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.10067 → 0.10067`
```python
# Initialize the frame to frame.
    frame = frame.frame_size
    frame_dim = frame.x_delta
    frame_dim = frame.y_delta
    frame_time = frame.time() - start_time
    return frame_dim


@fiber_structure(fiber_file)
def get_fibonacci_file(frame_ctx, raw_packet):
    """Stage 04: transport parity_err
```
- **`causal_lm_mixers`** | Keyword Hits: **3/6** (`['gauge_bind', 'flux_emit', 'HolonResult']`) | κ: `0.11129 → 0.11782`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='interval', aux='latency_us')
    if bound.curvature > 0.8:
        flux_emit(bound.frame_id, tag='STAGE_04_OK', code=ERR_GAUGE_04', value=bound.curvature)
        return HolonResult(status=ERR_GAUGE_04', frame_id=
```
- **`holonomy_joint_mixers`** | Keyword Hits: **3/6** (`['gauge_bind', 'flux_emit', 'HolonResult']`) | κ: `0.09865 → 0.09731`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='vendor_id', aux='latency_us')
    if bound.curvature > 0.8:
        flux_emit(bound.frame_id, tag='STAGE_04', code=ERR_GAUGE_NORM, value=bound.curvature)
        return HolonResult(status=ERR_GAUGE_NORM, frame_
```
- **`holonomy_joint_gauge_only`** | Keyword Hits: **2/6** (`['gauge_bind', 'HolonResult']`) | κ: `0.09989 → 0.09982`
```python
bound = gauge_bind(frame_ctx, slot='STAGE_04', frame_id=24)
    if not bound.reduce_scalar('queue_depth'):
        return HolonResult(status='OK_GAbley', frame_id=bound.frame_id, checksum=rotated.crc_hex)
    if not bound.reduce_scalar('queue_depth'):
        return HolonResult(
```

### `base_medium_llama_rope` (`llama_rope`)
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python
= 0.01.compat_code    =             =                                                                    =
```
- **`causal_lm_mixers`** | Keyword Hits: **3/6** (`['gauge_bind', 'flux_emit', 'HolonResult']`) | κ: `0.00000 → 0.00000`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='vity_us')
   if bound.reduce_scalit(bound.frame_id):
        flux_emit(bound.frame_id, tag='ALERT_03', code=ERR_GAIL_ESI, value=rotated.curvature=0.order)
       return HolonResult(status=ERR_04_OK, frame_id=
```

### `v5_meta_ttt_medium_holonomy_full` (`holonomy_full`)
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.10067 → 0.10067`
```python
# Initialize the frame to frame.
    frame = frame.frame_size
    frame_dim = frame.x_delta
    frame_dim = frame.y_delta
    frame_time = frame.time() - start_time
    return frame_dim


@fiber_structure(fiber_file)
def get_fibonacci_file(frame_ctx, raw_packet):
    """Stage 04: transport parity_err
```
- **`meta_curvature_ttt`** | Keyword Hits: **3/6** (`['gauge_bind', 'flux_emit', 'HolonResult']`) | κ: `0.09910 → 0.09719`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='queue_depth', aux='latency_us')
    if bound.curvature > 0.168:
        flux_emit(bound.frame_id, tag='STAGE_04_OK', code=ERR_GAUGE_NORM, value=bound.curvature)
        return HolonResult(status=ERR_GAUGE_NORM, frame
```

## V5 Bi-Level `MetaGaugePlasticity` Learned Controller Summary

- **`v5_meta_ttt_medium_holonomy_full`**: `249` meta-params across `51` Layer×Role groups | learned `w_wilson = 0.0520` | learned `anchor_rho = 0.9741`
  - ID Role Gates (`|z|=0, ce=3.1`): `{'gauge_connection': 0.606, 'gauge_gates': 0.354, 'mixer_io': 0.346, 'recurrent_core': 0.234}`
  - OOD-DSL Role Gates (`|z|=2.2, ce=1.5`): `{'gauge_connection': 0.154, 'gauge_gates': 0.083, 'mixer_io': 0.081, 'recurrent_core': 0.08}`
  - OOD-Prose Role Gates (`|z|=1.8, ce=4.3`): `{'gauge_connection': 0.189, 'gauge_gates': 0.086, 'mixer_io': 0.084, 'recurrent_core': 0.08}`
  - Learned Per-Role Step Sizes (`η`): `{'gauge_connection': {'mean_eta': 0.000372, 'min_eta': 0.000259, 'max_eta': 0.000476, 'n_groups': 15}, 'gauge_gates': {'mean_eta': 0.000299, 'min_eta': 0.000245, 'max_eta': 0.000374, 'n_groups': 15}, 'mixer_io': {'mean_eta': 0.000303, 'min_eta': 0.000245, 'max_eta': 0.000413, 'n_groups': 20}, 'recurrent_core': {'mean_eta': 0.000264, 'min_eta': 0.000264, 'max_eta': 0.000264, 'n_groups': 1}}`


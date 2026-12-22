# Holonomy-LM V4-Phase 1: Curvature-Driven Online Test-Time Gauge Training (`Curvature-TTT`) Report

- **Device**: `cuda:0` | **bf16**: `True` | **Window**: `256` tokens | **Base LR**: `0.0002` | **Inner Steps**: `1`
- **Strict Zero-Leakage Protocol**: Every chunk $c$ is evaluated FIRST under $\theta_c$ (including cross-boundary token $t_0$) BEFORE updating $\theta_c \to \theta_{c+1}$ on already-observed chunk $c$. Base weights $\theta_0$ are restored bit-identically between documents.

## Suite: `val_stream_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **23.79** | 23.58 | **22.67** | — | +0.0% | 1.000 | 1.00x | 69.7 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **24.18** | 24.00 | **23.20** | +0.53 (+2.3%) | +0.0% | 1.000 | 1.00x | 39.4 / 159.2 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **23.94** | 23.75 | **22.75** | — | +0.0% | 1.000 | 1.00x | 106.1 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **24.29** | 24.12 | **23.28** | +0.53 (+2.3%) | +2.3% | 1.001 | 1.00x | 104.7 / 332.7 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **24.01** | 23.82 | **22.83** | +0.08 (+0.4%) | -14.7% | 1.002 | 1.00x | 105.4 / 713.4 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **23.97** | 23.78 | **22.85** | +0.10 (+0.4%) | -0.1% | 1.000 | 0.51x | 129.8 / 486.9 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **23.94** | 23.75 | **22.75** | -0.00 (-0.0%) | -0.3% | 1.000 | 0.51x | 112.3 / 446.8 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **113.93** | 125.18 | **269.93** | — | +0.0% | 1.000 | 1.00x | 18.1 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **73.28** | 78.19 | **116.82** | -153.10 (-56.7%) | +0.0% | 1.000 | 1.00x | 17.9 / 60.0 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:27.0 → C2:22.5 → C4:24.0 → C6:26.9 → C8:27.7 → C10:15.1 → C12:19.5 → C14:25.9 → C15:26.0
- `curvature_only_connection`: C0:27.0 → C2:22.5 → C4:24.0 → C6:27.0 → C8:27.8 → C10:15.2 → C12:19.7 → C14:26.0 → C15:26.0
- `causal_lm_mixers`: C0:27.0 → C2:22.6 → C4:23.8 → C6:27.3 → C8:27.7 → C10:15.4 → C12:20.0 → C14:26.8 → C15:27.0
- `holonomy_joint_mixers`: C0:27.0 → C2:22.3 → C4:23.7 → C6:27.0 → C8:27.6 → C10:15.1 → C12:19.6 → C14:26.3 → C15:26.4
- `holonomy_joint_gauge_only`: C0:27.0 → C2:22.5 → C4:24.0 → C6:26.8 → C8:27.6 → C10:15.1 → C12:19.5 → C14:25.9 → C15:26.0

## Suite: `val_stream_L8192`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **24.51** | 24.00 | **34.53** | — | +0.0% | 1.000 | 1.00x | 35.4 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **25.00** | 24.50 | **35.01** | +0.47 (+1.4%) | +0.0% | 1.000 | 1.00x | 33.1 / 138.3 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **24.57** | 24.07 | **34.50** | — | +0.0% | 1.000 | 1.00x | 108.5 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **25.17** | 24.68 | **35.33** | +0.83 (+2.4%) | +1.8% | 1.001 | 1.00x | 110.0 / 360.8 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **24.61** | 24.12 | **34.59** | +0.09 (+0.3%) | -13.6% | 1.001 | 1.00x | 110.6 / 765.5 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **24.73** | 24.24 | **34.55** | +0.05 (+0.2%) | -0.1% | 1.000 | 0.50x | 112.0 / 466.6 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **24.55** | 24.06 | **34.48** | -0.03 (-0.1%) | -0.3% | 1.000 | 0.51x | 109.3 / 444.5 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **241.03** | 253.78 | **700.49** | — | +0.0% | 1.000 | 1.00x | 19.4 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **76.04** | 77.15 | **110.82** | -589.67 (-84.2%) | +0.0% | 1.000 | 1.00x | 19.7 / 68.6 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:46.2 → C4:6.9 → C8:25.2 → C12:17.8 → C16:32.7 → C20:27.5 → C24:30.8 → C28:41.1 → C31:57.2
- `curvature_only_connection`: C0:46.2 → C4:6.9 → C8:25.3 → C12:17.8 → C16:32.8 → C20:27.6 → C24:30.8 → C28:41.2 → C31:57.1
- `causal_lm_mixers`: C0:46.2 → C4:7.4 → C8:25.1 → C12:18.2 → C16:31.7 → C20:28.5 → C24:31.9 → C28:44.0 → C31:58.6
- `holonomy_joint_mixers`: C0:46.2 → C4:7.3 → C8:25.1 → C12:17.8 → C16:31.7 → C20:27.8 → C24:31.3 → C28:42.0 → C31:57.3
- `holonomy_joint_gauge_only`: C0:46.2 → C4:6.9 → C8:25.1 → C12:17.7 → C16:32.6 → C20:27.5 → C24:30.8 → C28:41.0 → C31:57.0

## Suite: `wikitext103_ood_L4096`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **73.15** | 72.35 | **72.82** | — | +0.0% | 1.000 | 1.00x | 33.9 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **48.37** | 46.54 | **45.19** | -27.62 (-37.9%) | +0.0% | 1.000 | 1.00x | 37.4 / 136.6 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **72.71** | 71.86 | **73.05** | — | +0.0% | 1.000 | 1.00x | 111.6 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **47.81** | 45.96 | **44.69** | -28.36 (-38.8%) | +1.1% | 1.000 | 1.00x | 126.6 / 385.3 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **72.71** | 71.86 | **73.22** | +0.17 (+0.2%) | -14.1% | 1.002 | 1.00x | 111.7 / 740.3 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **51.08** | 49.31 | **48.16** | -24.89 (-34.1%) | -1.8% | 0.999 | 0.49x | 86.2 / 468.9 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **71.00** | 70.06 | **70.72** | -2.32 (-3.2%) | -0.4% | 1.000 | 0.55x | 84.9 / 409.8 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **294.79** | 317.11 | **629.00** | — | +0.0% | 1.000 | 1.00x | 18.4 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **137.59** | 140.71 | **223.68** | -405.31 (-64.4%) | +0.0% | 1.000 | 1.00x | 18.2 / 61.6 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:86.7 → C2:69.4 → C4:67.1 → C6:86.2 → C8:73.2 → C10:79.6 → C12:60.2 → C14:70.6 → C15:75.4
- `curvature_only_connection`: C0:86.7 → C2:69.1 → C4:66.9 → C6:86.1 → C8:72.9 → C10:79.8 → C12:60.6 → C14:70.9 → C15:75.1
- `causal_lm_mixers`: C0:86.7 → C2:49.0 → C4:41.6 → C6:48.5 → C8:44.6 → C10:52.7 → C12:36.1 → C14:40.9 → C15:49.5
- `holonomy_joint_mixers`: C0:86.7 → C2:52.8 → C4:46.0 → C6:53.0 → C8:47.9 → C10:56.4 → C12:37.5 → C14:44.5 → C15:53.2
- `holonomy_joint_gauge_only`: C0:86.7 → C2:68.6 → C4:65.6 → C6:83.8 → C8:71.2 → C10:77.1 → C12:58.1 → C14:67.9 → C15:73.0

## Suite: `ood_novel_dsl`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **4.53** | 3.80 | **3.42** | — | +0.0% | 1.000 | 1.00x | 40.7 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **2.21** | 1.78 | **1.30** | -2.12 (-62.1%) | +0.0% | 1.000 | 1.00x | 37.5 / 136.8 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **4.24** | 3.52 | **3.18** | — | +0.0% | 1.000 | 1.00x | 81.4 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **2.22** | 1.77 | **1.30** | -1.88 (-59.1%) | +4.0% | 1.001 | 1.00x | 80.7 / 278.9 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **4.26** | 3.54 | **3.18** | -0.00 (-0.1%) | -15.5% | 1.001 | 1.00x | 84.5 / 633.6 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **2.24** | 1.78 | **1.32** | -1.87 (-58.6%) | -0.4% | 1.001 | 0.88x | 78.7 / 369.1 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **3.77** | 3.10 | **2.68** | -0.51 (-15.9%) | +2.0% | 1.000 | 0.58x | 79.1 / 349.7 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **72.44** | 72.13 | **238.51** | — | +0.0% | 1.000 | 1.00x | 18.2 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **11.75** | 10.44 | **11.85** | -226.66 (-95.0%) | +0.0% | 1.000 | 1.00x | 18.3 / 61.9 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:83.8 → C2:3.7 → C4:3.0 → C6:3.3 → C8:3.1 → C10:3.5 → C12:2.5 → C14:3.6 → C16:2.4
- `curvature_only_connection`: C0:83.8 → C2:3.8 → C4:3.0 → C6:3.4 → C8:3.2 → C10:3.6 → C12:2.5 → C14:3.6 → C16:2.3
- `causal_lm_mixers`: C0:83.8 → C2:3.4 → C4:1.9 → C6:1.6 → C8:1.5 → C10:1.5 → C12:1.2 → C14:1.3 → C16:1.2
- `holonomy_joint_mixers`: C0:83.8 → C2:3.3 → C4:1.9 → C6:1.6 → C8:1.5 → C10:1.5 → C12:1.2 → C14:1.4 → C16:1.1
- `holonomy_joint_gauge_only`: C0:83.8 → C2:3.7 → C4:2.8 → C6:2.9 → C8:2.8 → C10:2.9 → C12:2.2 → C14:3.0 → C16:2.0

## Suite: `ood_symbolic_spec`

| Run | Arch | Mode | Fast Params | Overall PPL | Chunks 1..N PPL | Last-Half PPL | vs Frozen (Last-Half) | Kappa Δ% | Gen-Norm Ret. | Mean LR Mult | Eval / Adapt (ms/chunk) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `frozen` | 0% | **3.36** | 2.68 | **2.50** | — | +0.0% | 1.000 | 1.00x | 26.0 / 0.0 |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | `causal_lm_mixers` | 20.0% (26.9M) | **1.99** | 1.54 | **1.23** | -1.27 (-50.7%) | +0.0% | 1.000 | 1.00x | 36.4 / 135.2 |
| `base_base_holonomy_full` | `holonomy_full` | `frozen` | 0% | **3.71** | 3.00 | **2.84** | — | +0.0% | 1.000 | 1.00x | 78.9 / 0.0 |
| `base_base_holonomy_full` | `holonomy_full` | `causal_lm_mixers` | 21.7% (29.4M) | **2.01** | 1.56 | **1.24** | -1.60 (-56.3%) | +4.2% | 1.000 | 1.00x | 79.4 / 274.6 |
| `base_base_holonomy_full` | `holonomy_full` | `curvature_only_connection` | 1.0% (1.4M) | **3.71** | 3.00 | **2.83** | -0.00 (-0.0%) | -16.9% | 1.001 | 1.00x | 80.8 / 618.6 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_mixers` | 21.3% (28.9M) | **2.04** | 1.58 | **1.25** | -1.59 (-56.1%) | +0.1% | 1.000 | 1.02x | 81.5 / 434.9 |
| `base_base_holonomy_full` | `holonomy_full` | `holonomy_joint_gauge_only` | 1.7% (2.3M) | **3.23** | 2.60 | **2.34** | -0.50 (-17.5%) | +2.9% | 1.001 | 0.58x | 81.2 / 435.6 |
| `base_base_llama_rope` | `llama_rope` | `frozen` | 0% | **64.74** | 62.92 | **249.05** | — | +0.0% | 1.000 | 1.00x | 18.1 / 0.0 |
| `base_base_llama_rope` | `llama_rope` | `causal_lm_mixers` | 20.8% (28.3M) | **16.39** | 14.53 | **25.70** | -223.35 (-89.7%) | +0.0% | 1.000 | 1.00x | 18.7 / 61.8 |

**Chunk-by-Chunk PPL Trajectory (`base_base_holonomy_full`)**:

- `frozen`: C0:85.1 → C2:3.0 → C4:2.7 → C6:2.8 → C8:2.8 → C10:2.8 → C12:3.0 → C14:2.9 → C15:2.7
- `curvature_only_connection`: C0:85.1 → C2:3.0 → C4:2.7 → C6:2.8 → C8:2.8 → C10:2.8 → C12:3.0 → C14:2.9 → C15:2.7
- `causal_lm_mixers`: C0:85.1 → C2:2.4 → C4:1.6 → C6:1.3 → C8:1.3 → C10:1.2 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_mixers`: C0:85.1 → C2:2.5 → C4:1.6 → C6:1.4 → C8:1.3 → C10:1.2 → C12:1.2 → C14:1.2 → C15:1.2
- `holonomy_joint_gauge_only`: C0:85.1 → C2:2.9 → C4:2.5 → C6:2.4 → C8:2.3 → C10:2.4 → C12:2.5 → C14:2.4 → C15:2.1

## Suite: Non-Stationary Regime Shift (`Clean Prose C0-3 → Corrupt Burst C4-5 → Clean Python Recovery C6-11`)

| Run | Mode | Phase A Clean PPL (κ / LR×) | Phase B Corrupt PPL (κ / LR× / Shield) | C6 Immediate Recovery | Phase C Mean PPL (κ / LR×) | Gen-Norm Ret. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `base_base_deltanet_hybrid` | `frozen` | 4.31 (`0.0000` / `1.00x`) | 16662.8 (`0.0000` / `1.00x` / `0/2`) | **11.66** | **2.30** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_deltanet_hybrid` | `causal_lm_mixers` | 3.23 (`0.0000` / `1.00x`) | 18683.9 (`0.0000` / `1.00x` / `0/2`) | **12.93** | **1.78** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `frozen` | 4.22 (`0.0541` / `1.00x`) | 15832.3 (`0.0765` / `1.00x` / `0/2`) | **10.27** | **2.23** (`0.0513` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `causal_lm_mixers` | 3.22 (`0.0544` / `1.00x`) | 17820.6 (`0.0707` / `1.00x` / `0/2`) | **11.14** | **1.73** (`0.0548` / `1.00x`) | 0.999 |
| `base_base_holonomy_full` | `curvature_only_connection` | 4.19 (`0.0420` / `1.00x`) | 15611.1 (`0.0499` / `1.00x` / `0/2`) | **10.12** | **2.22** (`0.0384` / `1.00x`) | 1.000 |
| `base_base_holonomy_full` | `holonomy_joint_mixers` | 3.37 (`0.0510` / `0.75x`) | 22820.2 (`0.0539` / `0.00x` / `2/2`) | **10.46** | **1.69** (`0.0482` / `0.77x`) | 0.998 |
| `base_base_holonomy_full` | `holonomy_joint_gauge_only` | 4.12 (`0.0536` / `0.59x`) | 16161.7 (`0.0757` / `0.00x` / `2/2`) | **10.28** | **2.16** (`0.0523` / `0.46x`) | 1.000 |
| `base_base_llama_rope` | `frozen` | 4.95 (`0.0000` / `1.00x`) | 21744.3 (`0.0000` / `1.00x` / `0/2`) | **227.49** | **153.17** (`0.0000` / `1.00x`) | 1.000 |
| `base_base_llama_rope` | `causal_lm_mixers` | 4.00 (`0.0000` / `1.00x`) | 30800.0 (`0.0000` / `1.00x` / `0/2`) | **555.67** | **52.79** (`0.0000` / `1.00x`) | 1.000 |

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
- **`causal_lm_mixers`** | Keyword Hits: **3/6** (`['gauge_bind', 'flux_emit', 'OK_GAUGE']`) | κ: `0.05697 → 0.06048`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='queue_depth', aux='latency_us')
    flux_emit(bound.frame_id, tag='STAGE_04_OK', code='OK_GAUGE', value=score)
    flux_emit(bound.frame_id, tag='STAGE_04_OK', code='OK_GAUGE', value=score)
    flux_emit(bound.frame_id, tag='
```
- **`holonomy_joint_mixers`** | Keyword Hits: **3/6** (`['gauge_bind', 'flux_emit', 'OK_GAUGE']`) | κ: `0.04961 → 0.05038`
```python
bound = gauge_bind(frame_ctx, slot='SLOT_04', primary='queue_depth')
    flux_emit(bound.frame_id, tag='STAGE_04_OK', code='OK_GAUGE', value=score)
    flux_emit(bound.frame_id, tag='STAGE_04_OK', code='OK_GAUGE', value=score)
    flux_emit(bound.frame_id, tag='STAGE_04_OK',
```
- **`holonomy_joint_gauge_only`** | Keyword Hits: **2/6** (`['HolonResult', 'OK_GAUGE']`) | κ: `0.05019 → 0.05126`
```python
return HolonResult(content='OK_GAUGE', frame_ctx=open(raw_packet))


@holon_kernel(fiber='SPIN4_LEFT', order=2, shard_id=05)
def kernel_stage_05(frame_ctx, raw_packet):
    """Stage 05: transport parity_err and packet_flux along SPIN4_LEFT fiber."""
    return HolonResult(content='OK_GAUGE', frame_ctx=open
```

### `base_base_llama_rope` (`llama_rope`)
- **`frozen`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python

```
- **`causal_lm_mixers`** | Keyword Hits: **0/6** (`[]`) | κ: `0.00000 → 0.00000`
```python

```


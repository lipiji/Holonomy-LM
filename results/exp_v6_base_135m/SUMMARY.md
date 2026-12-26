# Holonomy-LM V3.5 Experimental Comparison Summary

## 1. Base Pretraining Results

| Run | Arch | Params | tok/s | VRAM (MB) | Wilson (Δ%) | Think (Hi/Lo) | TT-Scale (K=1→Max) | OOD PPLs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `base_base_deltanet_hybrid` | `deltanet_hybrid` | 134,571,360 | 62,112 | 7901 | 0.0000 | — | — | L=512:31.3, L=1024:41.05, L=2048:39.672, L=4096:32.0 |
| `base_base_holonomy_full` | `holonomy_full` | 135,754,989 | 37,088 | 12662 | 0.0693 (+76.6%) | 1.82/1.75 | K1:43.71→K3:40.95 (K8:41.03) | L=512:31.166, L=1024:40.949, L=2048:39.361, L=4096:31.684 |
| `base_base_holonomy_v6` | `holonomy_v6` | 136,460,017 | 23,039 | 8085 | 0.0720 (+47.9%) | 1.54/1.55 | K1:42.06→K3:40.40 (K8:40.76) | L=512:30.928, L=1024:40.399, L=2048:39.502, L=4096:31.631 |
| `base_base_llama_rope` | `llama_rope` | 135,973,632 | 78,372 | 7930 | 0.0000 | — | — | L=512:32.41, L=1024:42.371, L=2048:78.404, L=4096:156.382 |
| `base_medium_deltanet_hybrid` | `deltanet_hybrid` | 343,062,280 | 26,150 | 12647 | 0.0000 | — | — | L=512:8.124, L=1024:10.314, L=2048:13.59, L=4096:15.584 |
| `base_medium_holonomy_full` | `holonomy_full` | 343,167,853 | 17,212 | 12778 | 0.0817 (+73.1%) | 2.01/1.56 | K1:10.56→K3:10.33 (K8:10.46) | L=512:8.199, L=1024:10.327, L=2048:13.662, L=4096:15.595 |
| `base_medium_llama_rope` | `llama_rope` | 343,843,840 | 35,574 | 12664 | 0.0000 | — | — | L=512:8.044, L=1024:10.228, L=2048:25.404, L=4096:83.406 |
| `v35_base_holonomy_full` | `holonomy_full` | 135,298,780 | 39,253 | 9670 | 0.0616 (+43.2%) | 2.20/1.31 | K1:41.07→K1:41.07 (K8:41.08) | L=512:31.228, L=1024:41.082, L=2048:39.595, L=4096:31.785 |
| `v4_base_holonomy_full` | `holonomy_full` | 135,312,622 | 43,405 | 12654 | 0.1000 (+82.2%) | 1.96/1.68 | K1:41.20→K2:41.19 (K8:41.34) | L=512:31.551, L=1024:41.194, L=2048:40.008, L=4096:32.101 |

## 2. Supervised Fine-Tuning (SFT) & GSM8K Results

| Run | Arch | Params | Dataset | SFT Val PPL | GSM8K Val PPL | GSM8K TT (K=1→6) | GSM8K EM% | Val Wilson |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `sft_base_deltanet_hybrid` | `deltanet_hybrid` | 134,571,360 | `sft_mix` | 10.18 | 3.40 | — | 4.69% | 0.0000 |
| `sft_base_holonomy_full` | `holonomy_full` | 135,754,989 | `sft_mix` | 10.12 | 3.43 | 3.68→3.43 | 3.12% | 0.0946 |
| `sft_base_holonomy_v6` | `holonomy_v6` | 136,460,017 | `sft_mix` | 10.21 | 3.30 | 3.46→3.33 | 1.56% | 0.0673 |
| `sft_base_llama_rope` | `llama_rope` | 135,973,632 | `sft_mix` | 10.43 | 3.43 | — | 1.56% | 0.0000 |
| `sft_medium_deltanet_hybrid` | `deltanet_hybrid` | 343,062,280 | `sft_mix` | 8.19 | 2.92 | — | 0.00% | 0.0000 |
| `sft_medium_holonomy_full` | `holonomy_full` | 343,167,853 | `sft_mix` | 8.10 | 2.96 | 3.02→3.00 | 0.00% | 0.0944 |
| `sft_medium_llama_rope` | `llama_rope` | 343,843,840 | `sft_mix` | 8.24 | 2.92 | — | 4.69% | 0.0000 |
| `v35_sft_holonomy_full` | `holonomy_full` | 135,298,780 | `sft_mix` | 10.21 | 3.35 | 3.35→3.35 | 4.69% | 0.0634 |
| `v4_sft_holonomy_full` | `holonomy_full` | 135,312,622 | `sft_mix` | 10.24 | 3.42 | 3.43→3.42 | 4.69% | 0.1086 |

## 3. State-Tracking & Dynamic-NIAH Arena (`arena_5way_tiny.json`, preset=`tiny`)

### Task: `var_exec` (train_L=24)

| Arch | Params | L=24 | L=64 | L=128 | L=256 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_v6` | 5,502,145 | 75.8% | 69.1% | 67.6% | 66.0% |
| `holonomy_full` | 5,456,793 | 43.9% | 40.7% | 41.6% | 40.1% |
| `deltanet_hybrid` | 5,453,592 | 39.2% | 36.7% | 37.8% | 36.3% |
| `llama_rope` | 5,416,192 | 32.3% | 30.1% | 30.9% | 27.6% |

### Task: `dyck_scope` (train_L=48)

| Arch | Params | L=48 | L=128 | L=256 | L=512 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_v6` | 5,500,097 | 100.0% | 99.8% | 98.9% | 98.1% |
| `holonomy_full` | 5,454,745 | 100.0% | 100.0% | 99.7% | 99.4% |
| `deltanet_hybrid` | 5,451,544 | 100.0% | 99.4% | 98.5% | 97.8% |
| `llama_rope` | 5,414,144 | 100.0% | 94.4% | 80.1% | 58.4% |

### Task: `s5_lm` (train_L=12)

| Arch | Params | L=12 | L=32 | L=64 | L=128 | L=256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `holonomy_v6` | 5,530,817 | 16.9% | 7.1% | 4.0% | 2.3% | 1.6% |
| `holonomy_full` | 5,485,465 | 3.6% | 2.0% | 1.4% | 1.1% | 1.0% |
| `deltanet_hybrid` | 5,482,264 | 15.6% | 6.2% | 3.6% | 2.2% | 1.5% |
| `llama_rope` | 5,444,864 | 9.2% | 4.4% | 2.5% | 1.6% | 1.3% |

### Task: `mqar_overwrite` (train_L=96)

| Arch | Params | L=96 | L=256 | L=512 | L=1024 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_v6` | 5,520,577 | 21.4% | 22.3% | 19.4% | 17.3% |
| `holonomy_full` | 5,475,225 | 21.0% | 23.6% | 21.1% | 21.4% |
| `deltanet_hybrid` | 5,472,024 | 90.3% | 90.8% | 90.5% | 87.6% |
| `llama_rope` | 5,434,624 | 16.8% | 7.5% | 5.3% | 3.6% |

### Task: `dynamic_niah` (train_L=128)

| Arch | Params | L=128 | L=512 | L=1024 | L=2048 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_v6` | 5,512,385 | 22.9% | 17.4% | 17.8% | 16.5% |
| `holonomy_full` | 5,467,033 | 22.8% | 15.7% | 17.1% | 18.2% |
| `deltanet_hybrid` | 5,463,832 | 31.1% | 19.8% | 19.5% | 18.9% |
| `llama_rope` | 5,426,432 | 19.9% | 10.4% | 5.9% | 5.5% |

## 3. State-Tracking & Dynamic-NIAH Arena (`arena_v45_tiny.json`, preset=`tiny`)

### Task: `var_exec` (train_L=24)

| Arch | Params | L=24 | L=64 | L=128 | L=256 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,457,817 | 91.7% | 84.8% | 83.6% | 82.6% |

### Task: `dyck_scope` (train_L=48)

| Arch | Params | L=48 | L=128 | L=256 | L=512 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,455,769 | 100.0% | 99.9% | 99.4% | 99.1% |

### Task: `s5_lm` (train_L=12)

| Arch | Params | L=12 | L=32 | L=64 | L=128 | L=256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,486,489 | 1.7% | 1.2% | 1.1% | 0.9% | 0.8% |

### Task: `mqar_overwrite` (train_L=96)

| Arch | Params | L=96 | L=256 | L=512 | L=1024 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,476,249 | 99.3% | 99.3% | 99.4% | 99.2% |

### Task: `dynamic_niah` (train_L=128)

| Arch | Params | L=128 | L=512 | L=1024 | L=2048 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,468,057 | 21.9% | 18.2% | 18.0% | 17.2% |

## 3. State-Tracking & Dynamic-NIAH Arena (`arena_v46_tiny.json`, preset=`tiny`)

### Task: `var_exec` (train_L=24)

| Arch | Params | L=24 | L=64 | L=128 | L=256 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,407,897 | 58.9% | 51.4% | 49.2% | 48.2% |

### Task: `dyck_scope` (train_L=48)

| Arch | Params | L=48 | L=128 | L=256 | L=512 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,405,849 | 100.0% | 99.9% | 99.4% | 98.9% |

### Task: `s5_lm` (train_L=12)

| Arch | Params | L=12 | L=32 | L=64 | L=128 | L=256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,436,569 | 82.7% | 36.3% | 18.6% | 10.1% | 5.4% |

### Task: `mqar_overwrite` (train_L=96)

| Arch | Params | L=96 | L=256 | L=512 | L=1024 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,426,329 | 21.6% | 22.7% | 21.2% | 20.4% |

### Task: `dynamic_niah` (train_L=128)

| Arch | Params | L=128 | L=512 | L=1024 | L=2048 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,418,137 | 74.2% | 47.5% | 46.0% | 45.5% |

## 3. State-Tracking & Dynamic-NIAH Arena (`arena_v4_tiny.json`, preset=`tiny`)

### Task: `var_exec` (train_L=24)

| Arch | Params | L=24 | L=64 | L=128 | L=256 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,407,642 | 91.8% | 84.7% | 84.0% | 82.3% |
| `deltanet_hybrid` | 5,453,592 | 59.4% | 50.6% | 48.9% | 46.5% |
| `llama_rope` | 5,416,192 | 33.4% | 30.4% | 30.7% | 27.1% |

### Task: `dyck_scope` (train_L=48)

| Arch | Params | L=48 | L=128 | L=256 | L=512 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,405,594 | 100.0% | 99.7% | 99.1% | 98.7% |
| `deltanet_hybrid` | 5,451,544 | 100.0% | 99.7% | 98.5% | 97.3% |
| `llama_rope` | 5,414,144 | 100.0% | 95.2% | 76.8% | 47.6% |

### Task: `s5_lm` (train_L=12)

| Arch | Params | L=12 | L=32 | L=64 | L=128 | L=256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,436,314 | 54.8% | 21.4% | 11.7% | 6.3% | 3.4% |
| `deltanet_hybrid` | 5,482,264 | 67.0% | 26.1% | 13.4% | 7.2% | 4.0% |
| `llama_rope` | 5,444,864 | 27.6% | 10.5% | 5.9% | 3.3% | 2.0% |

### Task: `mqar_overwrite` (train_L=96)

| Arch | Params | L=96 | L=256 | L=512 | L=1024 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,426,074 | 21.6% | 23.0% | 20.9% | 20.0% |
| `deltanet_hybrid` | 5,472,024 | 21.1% | 22.7% | 21.7% | 22.8% |
| `llama_rope` | 5,434,624 | 18.1% | 6.6% | 3.4% | 1.0% |

### Task: `dynamic_niah` (train_L=128)

| Arch | Params | L=128 | L=512 | L=1024 | L=2048 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,417,882 | 77.6% | 46.0% | 43.4% | 41.5% |
| `deltanet_hybrid` | 5,463,832 | 92.5% | 58.4% | 57.1% | 56.0% |
| `llama_rope` | 5,426,432 | 20.2% | 11.0% | 8.6% | 7.1% |

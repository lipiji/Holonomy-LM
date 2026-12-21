# Holonomy-LM V3 Experimental Comparison Summary

## 1. Base Pretraining Results

| Run | Arch | Params | tok/s | VRAM (MB) | Wilson (Δ%) | Think (Hi/Lo) | TT-Scale (K=1→6) | OOD PPLs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `base_small_deltanet_hybrid` | `deltanet_hybrid` | 57,282,552 | 67,783 | 3659 | 0.0000 | — | — | L=512:48.38, L=1024:50.188, L=2048:40.903, L=4096:39.296 |
| `base_small_holonomy_full` | `holonomy_full` | 57,506,560 | 30,697 | 4026 | 0.0435 (+12.6%) | 2.07/1.71 | 49.94→50.04 | L=512:47.642, L=1024:49.749, L=2048:40.657, L=4096:39.184 |
| `base_small_holonomy_pure` | `holonomy_pure` | 57,928,532 | 26,189 | 4035 | 0.0356 (+22.3%) | 2.05/1.66 | 59.03→59.07 | L=512:55.503, L=1024:58.929, L=2048:48.833, L=4096:48.354 |
| `base_small_llama_rope` | `llama_rope` | 57,745,920 | 98,300 | 3668 | 0.0000 | — | — | L=512:51.385, L=1024:53.2, L=2048:68.063, L=4096:135.3 |
| `base_small_mamba_hybrid` | `mamba_hybrid` | 57,245,616 | 71,250 | 3658 | 0.0000 | — | — | L=512:48.911, L=1024:50.766, L=2048:41.076, L=4096:39.625 |

## 2. Supervised Fine-Tuning (SFT) & GSM8K Results

| Run | Arch | Params | Dataset | SFT Val PPL | GSM8K Val PPL | GSM8K TT (K=1→6) | GSM8K EM% | Val Wilson |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `sft_small_deltanet_hybrid` | `deltanet_hybrid` | 57,282,552 | `sft_mix` | 18.36 | 5.19 | — | 3.12% | 0.0000 |
| `sft_small_holonomy_full` | `holonomy_full` | 57,506,560 | `sft_mix` | 18.17 | 5.26 | 5.28→5.26 | 1.56% | 0.0531 |
| `sft_small_holonomy_pure` | `holonomy_pure` | 57,928,532 | `sft_mix` | 22.14 | 7.09 | 7.10→7.11 | 1.56% | 0.0340 |
| `sft_small_llama_rope` | `llama_rope` | 57,745,920 | `sft_mix` | 18.98 | 5.17 | — | 1.56% | 0.0000 |
| `sft_small_mamba_hybrid` | `mamba_hybrid` | 57,245,616 | `sft_mix` | 18.39 | 5.31 | — | 0.00% | 0.0000 |

## 3. State-Tracking & Dynamic-NIAH Arena (`arena_5way_tiny.json`, preset=`tiny`)

### Task: `var_exec` (train_L=24)

| Arch | Params | L=24 | L=64 | L=128 | L=256 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,405,072 | 91.5% | 84.7% | 83.7% | 82.7% |
| `holonomy_pure` | 5,458,348 | 97.5% | 91.1% | 88.5% | 85.7% |
| `deltanet_hybrid` | 5,453,592 | 90.4% | 83.3% | 82.2% | 80.7% |
| `mamba_hybrid` | 5,443,312 | 50.9% | 41.5% | 39.5% | 36.9% |
| `llama_rope` | 5,416,192 | 31.8% | 30.3% | 30.7% | 28.0% |

### Task: `dyck_scope` (train_L=48)

| Arch | Params | L=48 | L=128 | L=256 | L=512 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,403,024 | 100.0% | 99.9% | 99.5% | 99.2% |
| `holonomy_pure` | 5,456,300 | 100.0% | 99.9% | 99.4% | 99.0% |
| `deltanet_hybrid` | 5,451,544 | 100.0% | 99.7% | 99.0% | 98.3% |
| `mamba_hybrid` | 5,441,264 | 100.0% | 98.7% | 96.8% | 95.5% |
| `llama_rope` | 5,414,144 | 100.0% | 92.0% | 73.2% | 43.9% |

### Task: `s5_lm` (train_L=12)

| Arch | Params | L=12 | L=32 | L=64 | L=128 | L=256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,433,744 | 38.2% | 15.5% | 8.4% | 4.5% | 2.7% |
| `holonomy_pure` | 5,487,020 | 1.6% | 1.0% | 0.9% | 0.9% | 0.9% |
| `deltanet_hybrid` | 5,482,264 | 60.7% | 23.3% | 12.0% | 6.5% | 3.7% |
| `mamba_hybrid` | 5,471,984 | 33.1% | 13.5% | 6.9% | 3.9% | 2.3% |
| `llama_rope` | 5,444,864 | 20.0% | 8.5% | 4.5% | 2.7% | 1.7% |

### Task: `mqar_overwrite` (train_L=96)

| Arch | Params | L=96 | L=256 | L=512 | L=1024 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,423,504 | 6.1% | 6.0% | 5.7% | 5.8% |
| `holonomy_pure` | 5,476,780 | 21.0% | 22.6% | 21.6% | 20.9% |
| `deltanet_hybrid` | 5,472,024 | 21.2% | 22.2% | 22.1% | 21.8% |
| `mamba_hybrid` | 5,461,744 | 14.3% | 14.2% | 13.0% | 11.7% |
| `llama_rope` | 5,434,624 | 16.1% | 6.6% | 5.0% | 1.1% |

### Task: `dynamic_niah` (train_L=128)

| Arch | Params | L=128 | L=512 | L=1024 | L=2048 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `holonomy_full` | 5,415,312 | 8.1% | 7.1% | 6.0% | 5.9% |
| `holonomy_pure` | 5,468,588 | 72.7% | 46.6% | 46.4% | 45.4% |
| `deltanet_hybrid` | 5,463,832 | 75.4% | 47.8% | 47.6% | 47.1% |
| `mamba_hybrid` | 5,453,552 | 28.3% | 14.8% | 15.7% | 14.2% |
| `llama_rope` | 5,426,432 | 17.9% | 13.7% | 12.5% | 8.8% |

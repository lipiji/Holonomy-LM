# Holonomy-LM V2 Experimental Comparison Summary

## 1. Base Pretraining Results

| Run | Arch | Params | tok/s | VRAM (MB) | Wilson | Think (Hi/Lo) | OOD PPLs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `base_small_deltanet_hybrid` | `deltanet_hybrid` | 57,282,552 | 65,505 | 3659 | 0.0000 | — | L=512:48.033, L=1024:49.791, L=2048:40.463, L=4096:39.105 |
| `base_small_holonomy_full` | `holonomy_full` | 57,643,260 | 35,571 | 4111 | 0.1566 | 1.00/1.00 | L=512:49.309, L=1024:51.428, L=2048:41.427, L=4096:39.903 |
| `base_small_holonomy_pure` | `holonomy_pure` | 59,006,628 | 32,025 | 4140 | 0.2163 | 1.00/1.00 | L=512:57.307, L=1024:61.325, L=2048:51.815, L=4096:51.614 |
| `base_small_llama_rope` | `llama_rope` | 57,745,920 | 94,864 | 3668 | 0.0000 | — | L=512:51.013, L=1024:53.083, L=2048:67.822, L=4096:132.512 |
| `base_small_mamba_hybrid` | `mamba_hybrid` | 58,032,048 | 71,270 | 3674 | 0.0000 | — | L=512:47.903, L=1024:49.926, L=2048:40.516, L=4096:39.17 |

## 2. Supervised Fine-Tuning (SFT) & GSM8K Results

| Run | Arch | Params | Dataset | SFT Val PPL | GSM8K Val PPL | GSM8K EM% | Val Wilson |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `sft_small_deltanet_hybrid` | `deltanet_hybrid` | 57,282,552 | `sft_mix` | 18.32 | 5.25 | 3.12% | 0.0000 |
| `sft_small_holonomy_full` | `holonomy_full` | 57,643,260 | `sft_mix` | 18.65 | 5.20 | 1.56% | 0.1245 |
| `sft_small_holonomy_pure` | `holonomy_pure` | 59,006,628 | `sft_mix` | 24.16 | 7.93 | 1.56% | 0.1578 |
| `sft_small_llama_rope` | `llama_rope` | 57,745,920 | `sft_mix` | 18.97 | 5.17 | 0.00% | 0.0000 |
| `sft_small_mamba_hybrid` | `mamba_hybrid` | 58,032,048 | `sft_mix` | 18.17 | 5.28 | 1.56% | 0.0000 |

# Holonomy-LM Experimental Comparison Summary

## 1. Base Pretraining Results

| Run | Arch | Preset | Params | Steps | Peak VRAM (MB) | Val Wilson | OOD PPLs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `base_small_deltanet` | `deltanet` | `small` | 50,459,904 | 3000 | 3600 | 0.0000 | L=512:58.541, L=1024:63.116, L=2048:53.919, L=4096:53.314 |
| `base_small_holonomy_full` | `holonomy_full` | `small` | 56,277,122 | 3000 | 3938 | 0.1013 | L=512:50.274, L=1024:52.556, L=2048:42.272, L=4096:40.553 |
| `base_small_holonomy_pure` | `holonomy_pure` | `small` | 57,185,282 | 3000 | 3957 | 0.1223 | L=512:59.281, L=1024:63.081, L=2048:54.144, L=4096:53.473 |
| `base_small_llama_rope` | `llama_rope` | `small` | 50,668,032 | 3000 | 3520 | 0.0000 | L=512:51.433, L=1024:52.852, L=2048:67.219, L=4096:133.352 |
| `base_small_mamba_ssm` | `mamba_ssm` | `small` | 50,361,408 | 3000 | 3599 | 0.0000 | L=512:60.816, L=1024:64.938, L=2048:54.276, L=4096:53.969 |

## 2. Supervised Fine-Tuning (SFT) Results

| Run | Arch | Params | Dataset | Steps | Val CE Loss | Val PPL | Val Wilson |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `sft_small_deltanet` | `deltanet` | 50,459,904 | `sft_mix` | 1500 | 3.2188 | 25.00 | 0.0000 |
| `sft_small_holonomy_full` | `holonomy_full` | 56,277,122 | `sft_mix` | 1500 | 2.9559 | 19.22 | 0.0823 |
| `sft_small_holonomy_pure` | `holonomy_pure` | 57,185,282 | `sft_mix` | 1500 | 3.2289 | 25.25 | 0.1064 |
| `sft_small_llama_rope` | `llama_rope` | 50,668,032 | `sft_mix` | 1500 | 2.9652 | 19.40 | 0.0000 |
| `sft_small_mamba_ssm` | `mamba_ssm` | 50,361,408 | `sft_mix` | 1500 | 3.2129 | 24.85 | 0.0000 |

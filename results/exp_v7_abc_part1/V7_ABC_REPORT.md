# Holonomy-LM V7-Continuous A / B / C

## 136M backfill

Token-weighted perplexity

| Arch | Step | Split | L | PPL | Batches | Limit | Windows | Scored tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| holonomy_v62 | 9000 | ID | 512 | 30.011 | 64 | 64 | 256 | 130816 |
| holonomy_v62 | 9000 | ID | 1024 | 28.909 | 64 | 64 | 256 | 261888 |
| holonomy_v62 | 9000 | ID | 2048 | 28.312 | 64 | 64 | 256 | 524032 |
| holonomy_v62 | 9000 | ID | 4096 | 29.232 | 64 | 64 | 256 | 1048320 |
| holonomy_v62 | 9000 | Wiki | 1024 | 62.817 | 128 | 128 | 256 | 261888 |
| holonomy_v62 | 9000 | Wiki | 4096 | 54.971 | 65 | 128 | 129 | 528255 |
| deltanet_hybrid | 9000 | ID | 512 | 29.992 | 64 | 64 | 256 | 130816 |
| deltanet_hybrid | 9000 | ID | 1024 | 28.898 | 64 | 64 | 256 | 261888 |
| deltanet_hybrid | 9000 | ID | 2048 | 28.318 | 64 | 64 | 256 | 524032 |
| deltanet_hybrid | 9000 | ID | 4096 | 29.303 | 64 | 64 | 256 | 1048320 |
| deltanet_hybrid | 9000 | Wiki | 1024 | 62.752 | 128 | 128 | 256 | 261888 |
| deltanet_hybrid | 9000 | Wiki | 4096 | 54.932 | 65 | 128 | 129 | 528255 |
| llama_rope | 9000 | ID | 512 | 31.115 | 64 | 64 | 256 | 130816 |
| llama_rope | 9000 | ID | 1024 | 29.803 | 64 | 64 | 256 | 261888 |
| llama_rope | 9000 | ID | 2048 | 57.452 | 64 | 64 | 256 | 524032 |
| llama_rope | 9000 | ID | 4096 | 149.09 | 64 | 64 | 256 | 1048320 |
| llama_rope | 9000 | Wiki | 1024 | 63.777 | 128 | 128 | 256 | 261888 |
| llama_rope | 9000 | Wiki | 4096 | 256.593 | 65 | 128 | 129 | 528255 |

## Mechanism Arena

preset=tiny · seed=42 · steps=2000 · batch_size=64 · eval_batches=8

A is the width-matched open-loop control. Zero feedback recovers A with shared weights. The stock V6.2 preset can have a different FFN width.

End EM requires all terminal queries correct. Quad EM uses four distinct states with verified XOR branch outcomes. Training time excludes evaluation.

### cond_a5

| Arch | L | Params | FFN | V6.2 FFN | Train s | Acc | End EM | Quad EM | Swap EM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v7_open_a | 8 | 5,287,180 | 768 | 832 | 424.73 | 20.00% | 0.00% | N/A | N/A |
| v7_open_a | 16 | 5,287,180 | 768 | 832 | 424.73 | 20.12% | 0.00% | N/A | N/A |
| v7_open_a | 32 | 5,287,180 | 768 | 832 | 424.73 | 20.04% | 0.00% | N/A | N/A |
| v7_open_a | 64 | 5,287,180 | 768 | 832 | 424.73 | 19.92% | 0.00% | N/A | N/A |
| v7_framefree_b | 8 | 5,324,060 | 768 | 832 | 418.74 | 19.96% | 0.00% | N/A | N/A |
| v7_framefree_b | 16 | 5,324,060 | 768 | 832 | 418.74 | 19.96% | 0.00% | N/A | N/A |
| v7_framefree_b | 32 | 5,324,060 | 768 | 832 | 418.74 | 20.00% | 0.00% | N/A | N/A |
| v7_framefree_b | 64 | 5,324,060 | 768 | 832 | 418.74 | 19.96% | 0.00% | N/A | N/A |
| v7_closed_c | 8 | 5,324,060 | 768 | 832 | 412.57 | 20.00% | 0.00% | N/A | N/A |
| v7_closed_c | 16 | 5,324,060 | 768 | 832 | 412.57 | 19.41% | 0.00% | N/A | N/A |
| v7_closed_c | 32 | 5,324,060 | 768 | 832 | 412.57 | 20.04% | 0.00% | N/A | N/A |
| v7_closed_c | 64 | 5,324,060 | 768 | 832 | 412.57 | 19.53% | 0.00% | N/A | N/A |
| v7_closed_c_g0 | 8 | 5,324,060 | 768 | 832 | 465.8 | 19.96% | 0.00% | N/A | N/A |
| v7_closed_c_g0 | 16 | 5,324,060 | 768 | 832 | 465.8 | 20.08% | 0.00% | N/A | N/A |
| v7_closed_c_g0 | 32 | 5,324,060 | 768 | 832 | 465.8 | 19.65% | 0.00% | N/A | N/A |
| v7_closed_c_g0 | 64 | 5,324,060 | 768 | 832 | 465.8 | 20.12% | 0.00% | N/A | N/A |

#### Read-port interventions

Both flip rates use only clean-correct episodes. Gap = opposite minus same (percentage points). Target EM scores all episodes after the opposite swap. N/A means unmeasured or no eligible episodes.

Paired results

| Arch | L | Eligible / total | Clean EM | Zero EM | Identity EM | Same orig EM | Opposite orig EM | Target EM | Same flip | Opposite flip | Gap (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v7_open_a | 8 | 0/128 | 0.00% | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| v7_open_a | 16 | 0/128 | 0.00% | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| v7_framefree_b | 8 | 0/128 | 0.00% | 0.00% | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| v7_framefree_b | 16 | 0/128 | 0.00% | 0.00% | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| v7_closed_c | 8 | 0/128 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | N/A | N/A | N/A |
| v7_closed_c | 16 | 0/128 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | N/A | N/A | N/A |
| v7_closed_c_g0 | 8 | 0/128 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | N/A | N/A | N/A |
| v7_closed_c_g0 | 16 | 0/128 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | N/A | N/A | N/A |

#### Geometry

| Arch | Compatibility | Random | Gap | Diffeo | Goldilocks | J (mean ± std) | Mean abs gamma |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v7_closed_c | 0.6297 | 0.7258 | 0.0962 | 100.00% | 0.00% | 0.9947 ± 0.0184 | 0.3262 |
| v7_closed_c_g0 | 0.5902 | 0.6831 | 0.0929 | 100.00% | 0.00% | 0.9983 ± 0.0255 | 0.3205 |

### dyn_alias_quad

| Arch | L | Params | FFN | V6.2 FFN | Train s | Acc | End EM | Quad EM | Swap EM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v7_open_a | 8 | 5,287,180 | 768 | 832 | 457.05 | 23.24% | 0.00% | 0.00% | N/A |
| v7_open_a | 16 | 5,287,180 | 768 | 832 | 457.05 | 16.50% | 0.20% | 0.00% | N/A |
| v7_open_a | 24 | 5,287,180 | 768 | 832 | 457.05 | 15.04% | 0.00% | 0.00% | N/A |
| v7_open_a | 48 | 5,287,180 | 768 | 832 | 457.05 | 11.67% | 0.00% | 0.00% | N/A |
| v7_framefree_b | 8 | 5,324,060 | 768 | 832 | 438.57 | 22.66% | 0.20% | 0.00% | N/A |
| v7_framefree_b | 16 | 5,324,060 | 768 | 832 | 438.57 | 16.02% | 0.00% | 0.00% | N/A |
| v7_framefree_b | 24 | 5,324,060 | 768 | 832 | 438.57 | 14.36% | 0.00% | 0.00% | N/A |
| v7_framefree_b | 48 | 5,324,060 | 768 | 832 | 438.57 | 11.28% | 0.00% | 0.00% | N/A |
| v7_closed_c | 8 | 5,324,060 | 768 | 832 | 439.86 | 16.21% | 0.00% | 0.00% | N/A |
| v7_closed_c | 16 | 5,324,060 | 768 | 832 | 439.86 | 13.72% | 0.20% | 0.00% | N/A |
| v7_closed_c | 24 | 5,324,060 | 768 | 832 | 439.86 | 13.92% | 0.00% | 0.00% | N/A |
| v7_closed_c | 48 | 5,324,060 | 768 | 832 | 439.86 | 10.99% | 0.00% | 0.00% | N/A |
| v7_closed_c_g0 | 8 | 5,324,060 | 768 | 832 | 429.7 | 22.07% | 0.20% | 0.00% | N/A |
| v7_closed_c_g0 | 16 | 5,324,060 | 768 | 832 | 429.7 | 16.65% | 0.00% | 0.00% | N/A |
| v7_closed_c_g0 | 24 | 5,324,060 | 768 | 832 | 429.7 | 14.21% | 0.00% | 0.00% | N/A |
| v7_closed_c_g0 | 48 | 5,324,060 | 768 | 832 | 429.7 | 11.91% | 0.00% | 0.00% | N/A |

#### Geometry

| Arch | Compatibility | Random | Gap | Diffeo | Goldilocks | J (mean ± std) | Mean abs gamma |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v7_closed_c | 0.7723 | 0.7336 | -0.0388 | 82.11% | 2.82% | 0.9935 ± 0.7641 | 1.0238 |
| v7_closed_c_g0 | 0.7362 | 0.7041 | -0.0322 | 92.33% | 4.72% | 0.9093 ± 0.3318 | 0.6154 |

### mqar_overwrite

| Arch | L | Params | FFN | V6.2 FFN | Train s | Acc | End EM | Quad EM | Swap EM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v7_open_a | 96 | 5,305,612 | 768 | 832 | 608.81 | 99.55% | 96.48% | N/A | N/A |
| v7_open_a | 256 | 5,305,612 | 768 | 832 | 608.81 | 99.27% | 94.73% | N/A | N/A |
| v7_open_a | 512 | 5,305,612 | 768 | 832 | 608.81 | 99.17% | 93.55% | N/A | N/A |
| v7_open_a | 1024 | 5,305,612 | 768 | 832 | 608.81 | 99.05% | 93.16% | N/A | N/A |
| v7_framefree_b | 96 | 5,342,492 | 768 | 832 | 635.69 | 21.77% | 0.00% | N/A | N/A |
| v7_framefree_b | 256 | 5,342,492 | 768 | 832 | 635.69 | 22.38% | 0.00% | N/A | N/A |
| v7_framefree_b | 512 | 5,342,492 | 768 | 832 | 635.69 | 21.13% | 0.00% | N/A | N/A |
| v7_framefree_b | 1024 | 5,342,492 | 768 | 832 | 635.69 | 20.83% | 0.00% | N/A | N/A |
| v7_closed_c | 96 | 5,342,492 | 768 | 832 | 624.74 | 99.33% | 94.92% | N/A | N/A |
| v7_closed_c | 256 | 5,342,492 | 768 | 832 | 624.74 | 99.30% | 94.92% | N/A | N/A |
| v7_closed_c | 512 | 5,342,492 | 768 | 832 | 624.74 | 98.87% | 91.99% | N/A | N/A |
| v7_closed_c | 1024 | 5,342,492 | 768 | 832 | 624.74 | 98.87% | 91.41% | N/A | N/A |
| v7_closed_c_g0 | 96 | 5,342,492 | 768 | 832 | 643.46 | 22.19% | 0.00% | N/A | N/A |
| v7_closed_c_g0 | 256 | 5,342,492 | 768 | 832 | 643.46 | 22.53% | 0.00% | N/A | N/A |
| v7_closed_c_g0 | 512 | 5,342,492 | 768 | 832 | 643.46 | 21.65% | 0.00% | N/A | N/A |
| v7_closed_c_g0 | 1024 | 5,342,492 | 768 | 832 | 643.46 | 18.97% | 0.00% | N/A | N/A |

#### Geometry

| Arch | Compatibility | Random | Gap | Diffeo | Goldilocks | J (mean ± std) | Mean abs gamma |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v7_closed_c | 0.7359 | 0.7437 | 0.0078 | 100.00% | 0.00% | 0.9765 ± 0.0347 | 1.0236 |
| v7_closed_c_g0 | 0.7402 | 0.7154 | -0.0248 | 99.88% | 0.00% | 0.9935 ± 0.0264 | 0.5229 |

### var_exec_blind_short

| Arch | L | Params | FFN | V6.2 FFN | Train s | Acc | End EM | Quad EM | Swap EM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v7_open_a | 8 | 5,287,180 | 768 | 832 | 391.51 | 88.77% | 66.41% | N/A | 58.59% |
| v7_open_a | 16 | 5,287,180 | 768 | 832 | 391.51 | 61.04% | 22.46% | N/A | 11.72% |
| v7_open_a | 24 | 5,287,180 | 768 | 832 | 391.51 | 34.18% | 2.93% | N/A | 1.56% |
| v7_open_a | 48 | 5,287,180 | 768 | 832 | 391.51 | 13.72% | 0.20% | N/A | 0.00% |
| v7_framefree_b | 8 | 5,324,060 | 768 | 832 | 409.94 | 30.08% | 0.98% | N/A | 0.00% |
| v7_framefree_b | 16 | 5,324,060 | 768 | 832 | 409.94 | 21.58% | 0.00% | N/A | 0.00% |
| v7_framefree_b | 24 | 5,324,060 | 768 | 832 | 409.94 | 17.97% | 0.20% | N/A | 0.00% |
| v7_framefree_b | 48 | 5,324,060 | 768 | 832 | 409.94 | 13.92% | 0.20% | N/A | 0.00% |
| v7_closed_c | 8 | 5,324,060 | 768 | 832 | 401.0 | 92.19% | 75.78% | N/A | 64.84% |
| v7_closed_c | 16 | 5,324,060 | 768 | 832 | 401.0 | 61.77% | 21.48% | N/A | 14.06% |
| v7_closed_c | 24 | 5,324,060 | 768 | 832 | 401.0 | 34.28% | 2.93% | N/A | 1.56% |
| v7_closed_c | 48 | 5,324,060 | 768 | 832 | 401.0 | 13.33% | 0.00% | N/A | 0.00% |
| v7_closed_c_g0 | 8 | 5,324,060 | 768 | 832 | 429.13 | 90.82% | 72.46% | N/A | 60.16% |
| v7_closed_c_g0 | 16 | 5,324,060 | 768 | 832 | 429.13 | 61.13% | 21.29% | N/A | 14.06% |
| v7_closed_c_g0 | 24 | 5,324,060 | 768 | 832 | 429.13 | 37.84% | 4.49% | N/A | 0.78% |
| v7_closed_c_g0 | 48 | 5,324,060 | 768 | 832 | 429.13 | 16.11% | 0.20% | N/A | 0.00% |

#### Geometry

| Arch | Compatibility | Random | Gap | Diffeo | Goldilocks | J (mean ± std) | Mean abs gamma |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v7_closed_c | 0.6432 | 0.7118 | 0.0686 | 97.22% | 6.86% | 0.9603 ± 0.2088 | 0.9150 |
| v7_closed_c_g0 | 0.8290 | 0.7296 | -0.0994 | 93.14% | 3.18% | 0.8867 ± 0.2925 | 0.9928 |


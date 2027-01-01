# Holonomy-LM V6.1 Single-Factor Scientific Discrimination Report

- **Data Audit**: `exact_doc_overlap = 0` | `train_docs = 176594` | `val_docs = 3032` | `train_sha256 = e65906d2d6ca0bfd...` | `val_sha256 = 864bfd8028cd3979...`

## 1. 6-Way Single-Factor State-Tracking Arena (K=1, Identical Decay 1.5..7.5, Identical SWA)

### Task: `var_exec_blind` (train_L=24)

| Arch | Params | Time(s) | L=24 | L=64 | L=128 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ablate_deltanet` | 5,158,680 | 99.2 | 14.9% | 13.2% | 13.3% |
| `ablate_dual_key` | 5,322,520 | 106.5 | 16.6% | 13.9% | 13.7% |
| `ablate_abelian_so2` | 5,251,200 | 109.3 | 11.9% | 12.8% | 11.5% |
| `ablate_spin4_all` | 5,415,680 | 110.8 | 14.7% | 14.8% | 12.3% |
| `ablate_spin4_dual_fiber` | 5,287,180 | 108.6 | 17.1% | 14.4% | 14.8% |
| `ablate_spin4_gauge_rope` | 5,287,180 | 168.2 | 16.8% | 14.8% | 13.7% |

**`var_exec_blind` Strict All-4 Exact Match & Order-Swap Non-Commutativity EM:**

| Arch | All4 L=24 | All4 L=64 | All4 L=128 | Swap L=24 | Swap L=64 | Swap L=128 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ablate_deltanet` | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `ablate_dual_key` | 0.0% | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% |
| `ablate_abelian_so2` | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `ablate_spin4_all` | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `ablate_spin4_dual_fiber` | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `ablate_spin4_gauge_rope` | 0.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

### Task: `var_exec` (train_L=24)

| Arch | Params | Time(s) | L=24 | L=64 | L=128 | L=256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ablate_deltanet` | 5,158,680 | 127.2 | 98.1% | 93.4% | 92.3% | 89.8% |
| `ablate_dual_key` | 5,322,520 | 138.7 | 58.4% | 49.4% | 46.5% | 44.4% |
| `ablate_abelian_so2` | 5,251,200 | 142.6 | 81.4% | 74.9% | 73.2% | 71.2% |
| `ablate_spin4_all` | 5,415,680 | 147.7 | 95.4% | 87.5% | 85.0% | 83.6% |
| `ablate_spin4_dual_fiber` | 5,287,180 | 142.2 | 96.1% | 89.1% | 88.5% | 85.7% |
| `ablate_spin4_gauge_rope` | 5,287,180 | 208.3 | 98.0% | 92.1% | 91.0% | 88.6% |

### Task: `dyck_scope` (train_L=48)

| Arch | Params | Time(s) | L=48 | L=128 | L=256 | L=512 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ablate_deltanet` | 5,156,632 | 153.2 | 100.0% | 99.8% | 98.9% | 97.5% |
| `ablate_dual_key` | 5,320,472 | 164.6 | 100.0% | 99.7% | 98.9% | 98.2% |
| `ablate_abelian_so2` | 5,249,152 | 170.6 | 100.0% | 99.9% | 99.2% | 98.5% |
| `ablate_spin4_all` | 5,413,632 | 179.3 | 100.0% | 99.9% | 99.3% | 98.8% |
| `ablate_spin4_dual_fiber` | 5,285,132 | 180.6 | 100.0% | 99.9% | 99.7% | 99.4% |
| `ablate_spin4_gauge_rope` | 5,285,132 | 226.0 | 100.0% | 99.7% | 99.1% | 98.2% |

### Task: `s5_lm` (train_L=12)

| Arch | Params | Time(s) | L=12 | L=32 | L=64 | L=128 | L=256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ablate_deltanet` | 5,187,352 | 73.9 | 89.3% | 37.7% | 19.5% | 10.2% | 5.5% |
| `ablate_dual_key` | 5,351,192 | 81.2 | 76.7% | 30.2% | 15.9% | 8.3% | 4.6% |
| `ablate_abelian_so2` | 5,279,872 | 91.9 | 95.6% | 48.2% | 24.3% | 12.6% | 6.7% |
| `ablate_spin4_all` | 5,444,352 | 98.8 | 96.8% | 50.5% | 25.7% | 13.2% | 7.0% |
| `ablate_spin4_dual_fiber` | 5,315,852 | 100.3 | 96.2% | 49.5% | 25.1% | 13.0% | 7.0% |
| `ablate_spin4_gauge_rope` | 5,315,852 | 136.3 | 95.8% | 52.0% | 26.3% | 14.1% | 7.3% |

### Task: `mqar_overwrite` (train_L=96)

| Arch | Params | Time(s) | L=96 | L=256 | L=512 | L=1024 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ablate_deltanet` | 5,177,112 | 173.4 | 99.0% | 99.3% | 99.4% | 99.1% |
| `ablate_dual_key` | 5,340,952 | 168.0 | 99.9% | 84.1% | 68.8% | 50.3% |
| `ablate_abelian_so2` | 5,269,632 | 178.1 | 21.9% | 21.9% | 20.2% | 18.7% |
| `ablate_spin4_all` | 5,434,112 | 187.5 | 21.5% | 22.5% | 20.4% | 17.1% |
| `ablate_spin4_dual_fiber` | 5,305,612 | 186.0 | 99.6% | 99.3% | 98.9% | 98.9% |
| `ablate_spin4_gauge_rope` | 5,305,612 | 242.3 | 44.5% | 47.4% | 43.3% | 38.2% |

### Task: `dynamic_niah` (train_L=128)

| Arch | Params | Time(s) | L=128 | L=512 | L=1024 | L=2048 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ablate_deltanet` | 5,168,920 | 294.6 | 71.8% | 47.0% | 46.5% | 46.7% |
| `ablate_dual_key` | 5,332,760 | 224.8 | 35.5% | 14.6% | 13.6% | 10.6% |
| `ablate_abelian_so2` | 5,261,440 | 230.6 | 72.5% | 47.6% | 47.0% | 46.7% |
| `ablate_spin4_all` | 5,425,920 | 251.7 | 71.4% | 46.9% | 46.1% | 45.9% |
| `ablate_spin4_dual_fiber` | 5,297,420 | 236.6 | 71.8% | 47.3% | 46.6% | 46.3% |
| `ablate_spin4_gauge_rope` | 5,297,420 | 302.1 | 71.6% | 47.3% | 46.4% | 46.2% |

## 2. Strictly Disjoint Zero-Overlap LM (`small`) + Zero-Shot WikiText-103

| Arch | Params | tok/s | VRAM (MB) | ID L=512 | ID L=1024 | ID L=2048 | ID L=4096 | Wiki L=1024 | Wiki L=4096 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ablate_deltanet` | 57,282,552 | 347,953 | 16600 | 43.707 | 49.689 | 54.043 | 46.300 | 0.00 | 0.00 |
| `ablate_dual_key` | 57,085,944 | 341,253 | 16781 | 43.515 | 50.214 | 54.292 | 46.520 | 0.00 | 0.00 |
| `ablate_abelian_so2` | 56,828,544 | 332,586 | 16964 | 43.444 | 49.568 | 54.027 | 46.261 | 0.00 | 0.00 |
| `ablate_spin4_all` | 56,841,984 | 329,484 | 17273 | 43.799 | 49.613 | 54.119 | 46.330 | 0.00 | 0.00 |
| `ablate_spin4_dual_fiber` | 56,957,820 | 329,352 | 16992 | 43.401 | 49.551 | 53.603 | 46.108 | 0.00 | 0.00 |
| `ablate_spin4_gauge_rope` | 56,957,820 | 258,595 | 17860 | 43.282 | 49.474 | 53.494 | 45.884 | 0.00 | 0.00 |


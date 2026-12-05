# Break-even law: speculation saves energy iff c < alpha

c = cost of one draft step as a fraction of a full forward pass (parameter counts); alpha = share of drafted tokens accepted. From the zero-parameter cost model with tokens per cycle = 1 + alpha k_eff: ratio < 1 exactly when c < alpha. With a verification overhead of gamma passes per cycle (CPU, post hoc) the threshold is c < alpha - gamma / k_eff.

## 1. Per configuration (development sweeps)

| Device / model | Configs | Sign agrees (c < alpha vs measured < 1) | With gamma | max abs(tpc - (1 + alpha k)) |
|---|---:|---:|---:|---:|
| T4 1B | 12 | 12/12 | n/a | 0.072 |
| Arc iGPU 1B | 12 | 11/12 | n/a | 0.046 |
| CPU 1B | 6 | 2/6 | 5/6 (gamma +0.38) | 0.071 |
| T4 Llama2-7B | 7 | 7/7 | n/a | 0.051 |

## 2. Per request (each speculative request paired with ordinary decoding of the same prompt and repeat)

| Device / model | Requests | Sign agrees | Agrees where abs(alpha - c) > 0.1 | Spearman predicted vs measured ratio | With gamma |
|---|---:|---:|---:|---:|---:|
| T4 1B | 384 | 334/384 (87%) | 242/250 (97%) | 0.94 | n/a |
| Arc iGPU 1B | 384 | 315/384 (82%) | 252/278 (91%) | 0.86 | n/a |
| CPU 1B | 72 | 39/72 (54%) | 27/50 (54%) | 0.70 | 56/72 |
| T4 Llama2-7B | 112 | 108/112 (96%) | 87/87 (100%) | 0.97 | n/a |

Per-configuration detail (alpha, c, margin alpha - c, predicted and measured ratio):

### T4 1B

| Config | alpha | c | alpha - c | Predicted | Measured |
|---|---:|---:|---:|---:|---:|
| d4_k3 | 0.634 | 0.409 | +0.225 | 0.777 | 0.724 |
| d4_k2 | 0.708 | 0.409 | +0.298 | 0.759 | 0.727 |
| d4_k4 | 0.573 | 0.409 | +0.164 | 0.812 | 0.745 |
| d4_k1 | 0.810 | 0.409 | +0.401 | 0.784 | 0.784 |
| d8_k2 | 0.788 | 0.606 | +0.182 | 0.869 | 0.831 |
| d8_k3 | 0.749 | 0.606 | +0.142 | 0.879 | 0.840 |
| d8_k1 | 0.889 | 0.606 | +0.283 | 0.856 | 0.850 |
| d8_k4 | 0.696 | 0.606 | +0.089 | 0.923 | 0.863 |
| d12_k2 | 0.913 | 0.803 | +0.110 | 0.930 | 0.896 |
| d12_k3 | 0.872 | 0.803 | +0.069 | 0.956 | 0.916 |
| d12_k4 | 0.847 | 0.803 | +0.044 | 0.970 | 0.922 |
| d12_k1 | 0.947 | 0.803 | +0.144 | 0.934 | 0.925 |

### Arc iGPU 1B

| Config | alpha | c | alpha - c | Predicted | Measured |
|---|---:|---:|---:|---:|---:|
| d4_k2 | 0.732 | 0.409 | +0.322 | 0.742 | 0.748 |
| d4_k3 | 0.690 | 0.409 | +0.281 | 0.731 | 0.752 |
| d4_k1 | 0.816 | 0.409 | +0.407 | 0.779 | 0.816 |
| d4_k4 | 0.543 | 0.409 | +0.134 | 0.840 | 0.853 |
| d8_k1 | 0.904 | 0.606 | +0.298 | 0.849 | 0.879 |
| d8_k2 | 0.819 | 0.606 | +0.213 | 0.844 | 0.881 |
| d8_k4 | 0.739 | 0.606 | +0.133 | 0.873 | 0.894 |
| d8_k3 | 0.756 | 0.606 | +0.149 | 0.874 | 0.915 |
| d12_k1 | 0.948 | 0.803 | +0.145 | 0.929 | 0.975 |
| d12_k2 | 0.919 | 0.803 | +0.116 | 0.925 | 0.977 |
| d12_k3 | 0.886 | 0.803 | +0.083 | 0.940 | 0.999 |
| d12_k4 | 0.867 | 0.803 | +0.063 | 0.953 | 1.008 |

### CPU 1B

| Config | alpha | c | alpha - c | Predicted | Measured |
|---|---:|---:|---:|---:|---:|
| d4_k3 | 0.552 | 0.409 | +0.142 | 0.850 | 0.996 |
| d4_k2 | 0.626 | 0.409 | +0.216 | 0.818 | 1.003 |
| d8_k2 | 0.714 | 0.606 | +0.107 | 0.923 | 1.065 |
| d4_k1 | 0.738 | 0.409 | +0.328 | 0.818 | 1.071 |
| d8_k1 | 0.837 | 0.606 | +0.231 | 0.878 | 1.081 |
| d12_k3 | 0.799 | 0.803 | -0.005 | 1.026 | 1.101 |

### T4 Llama2-7B

| Config | alpha | c | alpha - c | Predicted | Measured |
|---|---:|---:|---:|---:|---:|
| d4_k3 | 0.565 | 0.142 | +0.423 | 0.535 | 0.535 |
| d8_k4 | 0.647 | 0.265 | +0.382 | 0.581 | 0.570 |
| d8_k3 | 0.705 | 0.265 | +0.440 | 0.583 | 0.572 |
| d8_k2 | 0.745 | 0.265 | +0.480 | 0.620 | 0.606 |
| d12_k3 | 0.790 | 0.387 | +0.403 | 0.649 | 0.630 |
| d16_k3 | 0.842 | 0.510 | +0.333 | 0.724 | 0.698 |
| d24_k3 | 0.914 | 0.755 | +0.159 | 0.885 | 0.851 |

## 3. Draft-head ablation (T4 1B, Kaggle run A, 12 calibration prompts, 128 tokens)

Only the draft head changes, so only c changes; the model predicts each ratio from the head size alone. Ratios against the engine's ordinary decoding (the cost model's reference); last column against the lean ordinary loop. V* = head size at which c = alpha (larger heads cannot save energy at this acceptance).

| Config | Draft head | c | alpha | Predicted | Measured | Predicted change vs full head | Measured change | Measured vs lean | V* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d4_k2 | 128,256 | 0.409 | 0.685 | 0.762 | 0.819 | +0.0% | +0.0% | 0.930 | 294,816 |
| d4_k2 | 32,768 | 0.251 | 0.686 | 0.630 | 0.694 | -17.3% | -15.3% | 0.788 | 295,154 |
| d4_k2 | 16,384 | 0.224 | 0.686 | 0.607 | 0.686 | -20.3% | -16.2% | 0.779 | 295,154 |
| d4_k2 | 8,192 | 0.210 | 0.686 | 0.596 | 0.669 | -21.8% | -18.3% | 0.759 | 295,154 |
| d4_k3 | 128,256 | 0.409 | 0.609 | 0.783 | 0.758 | +0.0% | +0.0% | 0.860 | 248,413 |
| d4_k3 | 32,768 | 0.251 | 0.610 | 0.616 | 0.686 | -21.3% | -9.5% | 0.779 | 249,043 |
| d4_k3 | 16,384 | 0.224 | 0.610 | 0.587 | 0.672 | -25.0% | -11.4% | 0.763 | 249,043 |
| d4_k3 | 8,192 | 0.210 | 0.610 | 0.573 | 0.662 | -26.8% | -12.7% | 0.751 | 249,043 |
| d8_k3 | 128,256 | 0.606 | 0.718 | 0.887 | 0.871 | +0.0% | +0.0% | 0.989 | 195,737 |
| d8_k3 | 32,768 | 0.448 | 0.718 | 0.738 | 0.786 | -16.8% | -9.7% | 0.893 | 195,737 |
| d8_k3 | 16,384 | 0.421 | 0.718 | 0.713 | 0.784 | -19.6% | -10.0% | 0.890 | 195,737 |
| d8_k3 | 8,192 | 0.407 | 0.718 | 0.700 | 0.801 | -21.1% | -8.0% | 0.910 | 195,737 |

MAE 0.065, Spearman 0.90 over 12 points. Fails the pre-set accuracy criterion (MAE <= 0.05): the model ranks the heads but overstates what a smaller head saves.

Reading the table:

- **Fixed floor in the reduced head.** The model scales the head cost with the number of ids, so it predicts 8k < 16k < 32k by a clear step; measured, the three sizes are within a few percent of each other. Below about 32k ids the head is likely no longer the main cost (not measured separately: the final norm, the id gather and launch overhead of a small matmul remain). The model omits such fixed costs, so it overstates the saving of a smaller head.
- **V\* above the full vocabulary** (up to 295,154 vs 128,256 ids) means the full head is already below break-even at this acceptance: the reduced head makes a configuration that already saves save more; it does not turn a losing configuration into a winning one here.

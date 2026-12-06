# H1: cost model vs measured energy ratios

Pass: MAE <= 0.05 and Spearman >= 0.8. Zero-parameter model: verification costs one pass. One-parameter: +beta per drafted token (pre-specified) or +gamma per cycle (post hoc), fitted per sweep, scored leave-one-config-out.

## T4 1B (llama3.2-1b; LM head = 21.3% of a pass)

- Zero-parameter: MAE 0.036, Spearman 0.94, pass True; predicted best d4_k2 vs measured d4_k3 (regret 0.4%)
- Per drafted token (beta -0.046): MAE 0.010, Spearman 0.94, pass True; predicted best d4_k2 (regret 0.4%)
- Per-cycle, post hoc (gamma -0.075 passes): MAE 0.027, Spearman 0.87, pass True; predicted best d4_k2 (regret 0.4%)

| Config | Acceptance | Tokens/cycle | Draft step (passes) | Ideal | +beta | +gamma | Measured |
|---|---:|---:|---:|---:|---:|---:|---:|
| d4_k3 | 0.63 | 2.86 | 0.409 | 0.777 | 0.730 | 0.753 | 0.724 |
| d4_k2 | 0.71 | 2.39 | 0.409 | 0.759 | 0.721 | 0.728 | 0.727 |
| d4_k4 | 0.57 | 3.24 | 0.409 | 0.812 | 0.758 | 0.791 | 0.745 |
| d4_k1 | 0.81 | 1.80 | 0.409 | 0.784 | 0.757 | 0.733 | 0.784 |
| d8_k2 | 0.79 | 2.54 | 0.606 | 0.869 | 0.833 | 0.840 | 0.831 |
| d8_k3 | 0.75 | 3.20 | 0.606 | 0.879 | 0.836 | 0.856 | 0.840 |
| d8_k1 | 0.89 | 1.88 | 0.606 | 0.856 | 0.831 | 0.810 | 0.850 |
| d8_k4 | 0.70 | 3.70 | 0.606 | 0.923 | 0.876 | 0.905 | 0.863 |
| d12_k2 | 0.91 | 2.80 | 0.803 | 0.930 | 0.897 | 0.903 | 0.896 |
| d12_k3 | 0.87 | 3.55 | 0.803 | 0.956 | 0.917 | 0.935 | 0.916 |
| d12_k4 | 0.85 | 4.33 | 0.803 | 0.970 | 0.928 | 0.953 | 0.922 |
| d12_k1 | 0.95 | 1.93 | 0.803 | 0.934 | 0.910 | 0.889 | 0.925 |

## Arc iGPU 1B (llama3.2-1b; LM head = 21.3% of a pass)

- Zero-parameter: MAE 0.035, Spearman 0.98, pass True; predicted best d4_k3 vs measured d4_k2 (regret 0.5%)
- Per drafted token (beta +0.038): MAE 0.022, Spearman 0.97, pass True; predicted best d4_k3 (regret 0.5%)
- Per-cycle, post hoc (gamma +0.086 passes): MAE 0.017, Spearman 0.93, pass True; predicted best d4_k3 (regret 0.5%)

| Config | Acceptance | Tokens/cycle | Draft step (passes) | Ideal | +beta | +gamma | Measured |
|---|---:|---:|---:|---:|---:|---:|---:|
| d4_k2 | 0.73 | 2.45 | 0.409 | 0.742 | 0.775 | 0.780 | 0.748 |
| d4_k3 | 0.69 | 3.04 | 0.409 | 0.731 | 0.770 | 0.760 | 0.752 |
| d4_k1 | 0.82 | 1.81 | 0.409 | 0.779 | 0.799 | 0.828 | 0.816 |
| d4_k4 | 0.54 | 3.13 | 0.409 | 0.840 | 0.897 | 0.869 | 0.853 |
| d8_k1 | 0.90 | 1.89 | 0.606 | 0.849 | 0.868 | 0.897 | 0.879 |
| d8_k2 | 0.82 | 2.62 | 0.606 | 0.844 | 0.873 | 0.877 | 0.881 |
| d8_k4 | 0.74 | 3.91 | 0.606 | 0.873 | 0.914 | 0.895 | 0.894 |
| d8_k3 | 0.76 | 3.21 | 0.606 | 0.874 | 0.909 | 0.900 | 0.915 |
| d12_k1 | 0.95 | 1.94 | 0.803 | 0.929 | 0.948 | 0.973 | 0.975 |
| d12_k2 | 0.92 | 2.81 | 0.803 | 0.925 | 0.950 | 0.953 | 0.977 |
| d12_k3 | 0.89 | 3.61 | 0.803 | 0.940 | 0.969 | 0.962 | 0.999 |
| d12_k4 | 0.87 | 4.40 | 0.803 | 0.953 | 0.985 | 0.971 | 1.008 |

## CPU 1B (llama3.2-1b; LM head = 21.3% of a pass)

- Zero-parameter: MAE 0.168, Spearman 0.60, pass False; predicted best d4_k2 vs measured d4_k3 (regret 0.8%)
- Per drafted token (beta +0.183): MAE 0.085, Spearman -0.03, pass False; predicted best d4_k1 (regret 7.6%)
- Per-cycle, post hoc (gamma +0.383 passes): MAE 0.022, Spearman 0.89, pass True; predicted best d4_k2 (regret 0.8%)

| Config | Acceptance | Tokens/cycle | Draft step (passes) | Ideal | +beta | +gamma | Measured |
|---|---:|---:|---:|---:|---:|---:|---:|
| d4_k3 | 0.55 | 2.61 | 0.409 | 0.850 | 1.087 | 0.997 | 0.996 |
| d4_k2 | 0.63 | 2.21 | 0.409 | 0.818 | 0.976 | 0.988 | 1.003 |
| d8_k2 | 0.71 | 2.38 | 0.606 | 0.923 | 1.077 | 1.087 | 1.065 |
| d4_k1 | 0.74 | 1.72 | 0.409 | 0.818 | 0.911 | 1.029 | 1.071 |
| d8_k1 | 0.84 | 1.83 | 0.606 | 0.878 | 0.970 | 1.089 | 1.081 |
| d12_k3 | 0.80 | 3.31 | 0.803 | 1.026 | 1.212 | 1.145 | 1.101 |

## RTX 4060 1B (llama3.2-1b; LM head = 21.3% of a pass)

- Zero-parameter: MAE 0.030, Spearman 0.98, pass True; predicted best d4_k2 vs measured d4_k2 (regret 0.0%)
- Per drafted token (beta -0.035): MAE 0.014, Spearman 0.97, pass True; predicted best d4_k2 (regret 0.0%)
- Per-cycle, post hoc (gamma -0.076 passes): MAE 0.013, Spearman 0.98, pass True; predicted best d4_k2 (regret 0.0%)

| Config | Acceptance | Tokens/cycle | Draft step (passes) | Ideal | +beta | +gamma | Measured |
|---|---:|---:|---:|---:|---:|---:|---:|
| d4_k2 | 0.71 | 2.39 | 0.409 | 0.759 | 0.731 | 0.728 | 0.721 |
| d4_k3 | 0.63 | 2.87 | 0.409 | 0.775 | 0.739 | 0.749 | 0.739 |
| d4_k1 | 0.81 | 1.80 | 0.409 | 0.784 | 0.765 | 0.740 | 0.750 |
| d4_k4 | 0.57 | 3.25 | 0.409 | 0.810 | 0.770 | 0.788 | 0.754 |
| d8_k1 | 0.88 | 1.87 | 0.606 | 0.857 | 0.839 | 0.816 | 0.818 |
| d8_k2 | 0.78 | 2.53 | 0.606 | 0.874 | 0.848 | 0.845 | 0.838 |
| d8_k3 | 0.76 | 3.25 | 0.606 | 0.866 | 0.834 | 0.843 | 0.842 |
| d8_k4 | 0.71 | 3.78 | 0.606 | 0.903 | 0.865 | 0.883 | 0.877 |
| d12_k1 | 0.94 | 1.93 | 0.803 | 0.934 | 0.917 | 0.894 | 0.901 |
| d12_k2 | 0.91 | 2.80 | 0.803 | 0.931 | 0.905 | 0.902 | 0.930 |
| d12_k4 | 0.85 | 4.34 | 0.803 | 0.968 | 0.936 | 0.951 | 0.936 |
| d12_k3 | 0.87 | 3.56 | 0.803 | 0.954 | 0.922 | 0.932 | 0.953 |

## T4 Llama2-7B (llama2-7b; LM head = 2.0% of a pass)

- Zero-parameter: MAE 0.305, Spearman 0.89, pass False; predicted best d4_k3 vs measured d4_k3 (regret 0.0%)
- Per drafted token (beta -0.319): MAE 0.052, Spearman 0.82, pass False; predicted best d4_k3 (regret 0.0%)
- Per-cycle, post hoc (gamma -0.939 passes): MAE 0.040, Spearman 0.96, pass True; predicted best d4_k3 (regret 0.0%)

| Config | Acceptance | Tokens/cycle | Draft step (passes) | Ideal | +beta | +gamma | Measured |
|---|---:|---:|---:|---:|---:|---:|---:|
| d4_k3 | 0.56 | 2.66 | 0.142 | 0.535 | 0.163 | 0.170 | 0.235 |
| d8_k3 | 0.70 | 3.07 | 0.265 | 0.583 | 0.275 | 0.280 | 0.264 |
| d8_k2 | 0.74 | 2.46 | 0.265 | 0.620 | 0.373 | 0.230 | 0.271 |
| d8_k4 | 0.65 | 3.53 | 0.265 | 0.581 | 0.210 | 0.320 | 0.276 |
| d12_k3 | 0.79 | 3.33 | 0.387 | 0.649 | 0.369 | 0.374 | 0.314 |
| d16_k3 | 0.84 | 3.48 | 0.510 | 0.724 | 0.454 | 0.458 | 0.428 |
| d24_k3 | 0.91 | 3.67 | 0.755 | 0.885 | 0.623 | 0.626 | 0.653 |

## T4 CodeLlama-7B (codellama-7b; LM head = 2.0% of a pass)

- Zero-parameter: MAE 0.028, Spearman 1.00, pass True; predicted best d4_k3 vs measured d4_k3 (regret 0.0%)
- Per drafted token (beta +0.028): MAE 0.010, Spearman 0.98, pass True; predicted best d4_k3 (regret 0.0%)
- Per-cycle, post hoc (gamma +0.083 passes): MAE 0.009, Spearman 1.00, pass True; predicted best d4_k3 (regret 0.0%)

| Config | Acceptance | Tokens/cycle | Draft step (passes) | Ideal | +beta | +gamma | Measured |
|---|---:|---:|---:|---:|---:|---:|---:|
| d4_k3 | 0.52 | 2.54 | 0.142 | 0.560 | 0.591 | 0.591 | 0.602 |
| d4_k4 | 0.45 | 2.76 | 0.142 | 0.567 | 0.606 | 0.595 | 0.610 |
| d4_k2 | 0.61 | 2.20 | 0.142 | 0.583 | 0.606 | 0.619 | 0.628 |
| d8_k3 | 0.66 | 2.95 | 0.265 | 0.607 | 0.635 | 0.635 | 0.632 |
| d8_k4 | 0.59 | 3.33 | 0.265 | 0.617 | 0.651 | 0.641 | 0.644 |
| d8_k2 | 0.73 | 2.44 | 0.265 | 0.625 | 0.647 | 0.660 | 0.656 |
| d12_k3 | 0.71 | 3.09 | 0.387 | 0.698 | 0.725 | 0.725 | 0.719 |
| d16_k3 | 0.79 | 3.34 | 0.510 | 0.754 | 0.780 | 0.780 | 0.768 |
| d24_k3 | 0.90 | 3.63 | 0.755 | 0.891 | 0.915 | 0.915 | 0.894 |


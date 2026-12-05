# H1: cost model vs measured energy ratios

Pass: MAE <= 0.05 and Spearman >= 0.8. Zero-parameter model: verification costs one pass. One-parameter: +beta per drafted token (pre-specified) or +gamma per cycle (post hoc), fitted per sweep, scored leave-one-config-out.

## CodeLlama-7B T4 (codellama-7b; LM head = 2.0% of a pass)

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


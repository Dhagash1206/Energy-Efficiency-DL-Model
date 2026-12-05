# Analytical energy model

Fit on 314 requests, evaluated on 224.
R^2 in-sample 0.994; leave-one-prompt-out 0.993.

| Coefficient | J |
|---|---:|
| full-depth pass (verify / ordinary step), c_verify | 3.0171 |
| draft pass in full-model units, c_draft | 2.7298 |
| extra verified position, c_pos | 0.5882 |
| prefill per prompt token, c_prefill | -0.05075 |
| per-request constant, c_0 | 5.1854 |

Draft cost relative to a full pass at equal depth: 0.90 (1.0 = proportional to layers).
Extra verified position relative to a full pass: 0.195 (memory-bound regime: near 0).

Acceptance by draft depth: d4: 0.765, d8: 0.807, d12: 0.920

| Config | Measured J/tok | Predicted J/tok | alpha | Break-even alpha vs ordinary |
|---|---:|---:|---:|---:|
| d0_k0 | 2.9805 | 2.8160 | - | n/a |
| d4_k2 | 2.4179 | 2.1638 | 0.765 | 0.545 |
| d8_k3 | 2.9427 | 2.7719 | 0.807 | 0.798 |
| d12_k3 | 3.0499 | 2.8782 | 0.920 | 0.934 |

Spearman rank correlation (measured vs predicted): 1.000; mean absolute error 6.9%.
Best measured: `d4_k2`; best predicted: `d4_k2`.

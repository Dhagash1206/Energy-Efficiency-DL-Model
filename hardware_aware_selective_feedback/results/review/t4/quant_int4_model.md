# Analytical energy model

Fit on 216 requests, evaluated on 216.
R^2 in-sample 0.995; leave-one-prompt-out 0.995.

| Coefficient | J |
|---|---:|
| full-depth pass (verify / ordinary step), c_verify | 1.3688 |
| draft pass in full-model units, c_draft | 0.6720 |
| extra verified position, c_pos | 0.6264 |
| prefill per prompt token, c_prefill | 0.07723 |
| per-request constant, c_0 | -2.7391 |

Draft cost relative to a full pass at equal depth: 0.49 (1.0 = proportional to layers).
Extra verified position relative to a full pass: 0.458 (memory-bound regime: near 0).

Acceptance by draft depth: d4: 0.849, d8: 0.911, d12: 0.955

| Config | Measured J/tok | Predicted J/tok | alpha | Break-even alpha vs ordinary |
|---|---:|---:|---:|---:|
| d0_k0 | 1.4180 | 1.4024 | - | n/a |
| d4_k1 | 1.1549 | 1.2033 | 0.849 | 0.580 |
| d4_k2 | 1.2056 | 1.1842 | 0.849 | 0.688 |
| d4_k3 | 1.1746 | 1.2124 | 0.849 | 0.752 |
| d8_k1 | 1.2502 | 1.2536 | 0.911 | 0.703 |
| d8_k2 | 1.2356 | 1.2354 | 0.911 | 0.787 |
| d12_k3 | 1.2999 | 1.3061 | 0.955 | 0.907 |

Spearman rank correlation (measured vs predicted): 0.893; mean absolute error 1.6%.
Best measured: `d4_k1`; best predicted: `d4_k2`.

# Analytical energy model

Fit on 570 requests, evaluated on 1034.
R^2 in-sample 0.985; leave-one-prompt-out 0.980.

| Coefficient | J |
|---|---:|
| full-depth pass (verify / ordinary step), c_verify | 1.0744 |
| draft pass in full-model units, c_draft | 0.9258 |
| extra verified position, c_pos | 0.1791 |
| prefill per prompt token, c_prefill | 0.01019 |
| per-request constant, c_0 | 3.8916 |

Draft cost relative to a full pass at equal depth: 0.86 (1.0 = proportional to layers).
Extra verified position relative to a full pass: 0.167 (memory-bound regime: near 0).

Acceptance by draft depth: d4: 0.641, d8: 0.777, d12: 0.901

| Config | Measured J/tok | Predicted J/tok | alpha | Break-even alpha vs ordinary |
|---|---:|---:|---:|---:|
| d0_k0 | 1.2528 | 1.1853 | - | n/a |
| d4_k2 | 1.0245 | 1.0347 | 0.641 | 0.507 |
| d4_k3 | 1.4461 | 1.1069 | 0.641 | 0.591 |
| d8_k3 | 1.2146 | 1.1645 | 0.777 | 0.764 |
| d12_k3 | 1.2419 | 1.1834 | 0.901 | 0.900 |

Spearman rank correlation (measured vs predicted): 0.400; mean absolute error 7.7%.
Best measured: `d4_k2`; best predicted: `d4_k2`.

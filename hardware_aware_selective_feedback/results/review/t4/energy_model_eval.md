# Analytical energy model

Fit on 392 requests, evaluated on 1055.
R^2 in-sample 0.999; leave-one-prompt-out 0.999.

| Coefficient | J |
|---|---:|
| full-depth pass (verify / ordinary step), c_verify | 1.4641 |
| draft pass in full-model units, c_draft | 1.1395 |
| extra verified position, c_pos | 0.2328 |
| prefill per prompt token, c_prefill | -0.00842 |
| per-request constant, c_0 | 1.5614 |

Draft cost relative to a full pass at equal depth: 0.78 (1.0 = proportional to layers).
Extra verified position relative to a full pass: 0.159 (memory-bound regime: near 0).

Acceptance by draft depth: d4: 0.653, d8: 0.776, d12: 0.900

| Config | Measured J/tok | Predicted J/tok | alpha | Break-even alpha vs ordinary |
|---|---:|---:|---:|---:|
| d0_k0 | 1.5135 | 1.4324 | - | n/a |
| d4_k3 | 1.3127 | 1.2485 | 0.653 | 0.564 |
| d8_k3 | 1.4232 | 1.3285 | 0.776 | 0.728 |
| d12_k1 | 1.4955 | 1.3113 | 0.900 | 0.743 |
| d12_k3 | 1.4593 | 1.3429 | 0.900 | 0.859 |

Spearman rank correlation (measured vs predicted): 0.700; mean absolute error 7.4%.
Best measured: `d4_k3`; best predicted: `d4_k3`.

# Analytical energy model

Fit on 126 requests, evaluated on 126.
R^2 in-sample 0.999; leave-one-prompt-out 0.999.

| Coefficient | J |
|---|---:|
| full-depth pass (verify / ordinary step), c_verify | 2.5465 |
| draft pass in full-model units, c_draft | 2.0182 |
| extra verified position, c_pos | 0.4411 |
| prefill per prompt token, c_prefill | 0.02024 |
| per-request constant, c_0 | -1.6283 |

Draft cost relative to a full pass at equal depth: 0.79 (1.0 = proportional to layers).
Extra verified position relative to a full pass: 0.173 (memory-bound regime: near 0).

Acceptance by draft depth: d4: 0.874, d8: 0.898, d12: 0.949

| Config | Measured J/tok | Predicted J/tok | alpha | Break-even alpha vs ordinary |
|---|---:|---:|---:|---:|
| d0_k0 | 2.5317 | 2.5511 | - | n/a |
| d4_k1 | 1.9140 | 1.8676 | 0.874 | 0.371 |
| d4_k2 | 1.6719 | 1.6861 | 0.874 | 0.496 |
| d4_k3 | 1.4955 | 1.6320 | 0.874 | 0.581 |
| d8_k1 | 2.1124 | 2.1108 | 0.898 | 0.569 |
| d8_k2 | 2.0598 | 2.0195 | 0.898 | 0.679 |
| d12_k3 | 2.2606 | 2.2736 | 0.949 | 0.873 |

Spearman rank correlation (measured vs predicted): 1.000; mean absolute error 2.3%.
Best measured: `d4_k3`; best predicted: `d4_k3`.

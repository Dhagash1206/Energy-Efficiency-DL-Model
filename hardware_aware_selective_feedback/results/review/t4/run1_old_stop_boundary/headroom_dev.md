# Oracle headroom for configuration-selecting controllers

Prompts: 6, repeats: 2, configurations: 13. Reference: `d0_k0`.

Saving is relative to the reference fixed configuration (positive = less energy).
`per_prompt` is optimistic (it picks winners on the same noisy data);
`per_prompt_crossfit` is the honest ceiling when repeats >= 2.

| Strategy | J/token | Saving vs fixed | 95% CI (prompt bootstrap) |
|---|---:|---:|---|
| ordinary | 1.3598 | +0.00% | [+0.00%, +0.00%] |
| global_fixed | 0.9153 | +32.69% | [+20.31%, +41.76%] |
| per_dataset | 0.9153 | +32.69% | [+20.42%, +41.76%] |
| per_prompt | 0.9027 | +33.61% | [+22.20%, +43.26%] |
| frozen_fixed | 1.3598 | +0.00% | [+0.00%, +0.00%] |
| per_prompt_crossfit | 0.9089 | +33.16% | [+20.86%, +42.80%] |

Best single configuration in hindsight: `d4_k3`.
Best per dataset: {'gsm8k': 'd4_k3', 'humaneval': 'd4_k3'}.
Per-prompt oracle choices: {'d4_k2': 1, 'd4_k4': 2, 'd4_k3': 2, 'd8_k1': 1}.

## Energy per token by configuration

| Config | J/token |
|---|---:|
| d4_k3 | 0.9153 |
| d4_k4 | 0.9342 |
| d4_k2 | 0.9700 |
| d4_k1 | 1.0479 |
| d8_k3 | 1.0710 |
| d8_k4 | 1.0775 |
| d8_k2 | 1.1118 |
| d8_k1 | 1.1393 |
| d12_k4 | 1.1932 |
| d12_k3 | 1.2000 |
| d12_k2 | 1.2026 |
| d12_k1 | 1.2507 |
| d0_k0 | 1.3598 |

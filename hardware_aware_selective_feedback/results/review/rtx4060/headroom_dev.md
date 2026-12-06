# Oracle headroom for configuration-selecting controllers

Prompts: 14, repeats: 3, configurations: 13. Reference: `d4_k3`.

Saving is relative to the reference fixed configuration (positive = less energy).
`per_prompt` is optimistic (it picks winners on the same noisy data);
`per_prompt_crossfit` is the honest ceiling when repeats >= 2.

| Strategy | J/token | Saving vs fixed | 95% CI (prompt bootstrap) |
|---|---:|---:|---|
| ordinary | 1.1622 | -33.75% | [-50.30%, -14.63%] |
| global_fixed | 0.8530 | +1.83% | [-0.84%, +5.51%] |
| per_dataset | 0.8333 | +4.10% | [-0.96%, +8.87%] |
| per_prompt | 0.7964 | +8.34% | [+5.13%, +13.51%] |
| frozen_fixed | 0.8689 | +0.00% | [+0.00%, +0.00%] |
| per_prompt_crossfit | 0.8090 | +6.90% | [+3.11%, +12.17%] |

Best single configuration in hindsight: `d4_k2`.
Best per dataset: {'gsm8k': 'd4_k1', 'humaneval': 'd4_k4'}.
Per-prompt oracle choices: {'d4_k2': 4, 'd4_k4': 2, 'd4_k3': 1, 'd8_k1': 2, 'd8_k3': 1, 'd12_k1': 1, 'd12_k2': 1, 'd4_k1': 2}.

## Energy per token by configuration

| Config | J/token |
|---|---:|
| d4_k2 | 0.8530 |
| d4_k3 | 0.8689 |
| d4_k1 | 0.8838 |
| d4_k4 | 0.8901 |
| d8_k1 | 0.9442 |
| d8_k2 | 0.9790 |
| d8_k3 | 0.9866 |
| d8_k4 | 1.0392 |
| d12_k1 | 1.0425 |
| d12_k4 | 1.0787 |
| d12_k2 | 1.0837 |
| d12_k3 | 1.0937 |
| d0_k0 | 1.1622 |

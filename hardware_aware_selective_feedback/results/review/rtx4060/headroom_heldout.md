# Oracle headroom for configuration-selecting controllers

Prompts: 18, repeats: 2, configurations: 13. Reference: `d4_k2`.

Saving is relative to the reference fixed configuration (positive = less energy).
`per_prompt` is optimistic (it picks winners on the same noisy data);
`per_prompt_crossfit` is the honest ceiling when repeats >= 2.

| Strategy | J/token | Saving vs fixed | 95% CI (prompt bootstrap) |
|---|---:|---:|---|
| ordinary | 1.1756 | -21.84% | [-32.55%, -9.31%] |
| global_fixed | 0.9649 | +0.00% | [+0.00%, +0.00%] |
| per_dataset | 0.9464 | +1.91% | [-0.08%, +4.25%] |
| per_prompt | 0.8949 | +7.25% | [+4.80%, +9.73%] |
| frozen_fixed | 0.9649 | +0.00% | [+0.00%, +0.00%] |
| per_prompt_crossfit | 0.9232 | +4.32% | [+0.87%, +7.42%] |

Best single configuration in hindsight: `d4_k2`.
Best per dataset: {'gsm8k': 'd4_k1', 'humaneval': 'd4_k2'}.
Per-prompt oracle choices: {'d4_k1': 7, 'd8_k1': 3, 'd4_k2': 2, 'd12_k4': 1, 'd12_k1': 1, 'd4_k3': 1, 'd4_k4': 1, 'd8_k2': 1, 'd12_k3': 1}.

## Energy per token by configuration

| Config | J/token |
|---|---:|
| d4_k2 | 0.9649 |
| d4_k1 | 0.9742 |
| d8_k1 | 1.0448 |
| d4_k3 | 1.0483 |
| d8_k2 | 1.0925 |
| d12_k2 | 1.1187 |
| d12_k1 | 1.1237 |
| d4_k4 | 1.1401 |
| d8_k3 | 1.1455 |
| d12_k3 | 1.1667 |
| d0_k0 | 1.1756 |
| d12_k4 | 1.1855 |
| d8_k4 | 1.2118 |

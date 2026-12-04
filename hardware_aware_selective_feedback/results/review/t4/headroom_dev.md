# Oracle headroom for configuration-selecting controllers

Prompts: 14, repeats: 2, configurations: 13. Reference: `d4_k2`.

Saving is relative to the reference fixed configuration (positive = less energy).
`per_prompt` is optimistic (it picks winners on the same noisy data);
`per_prompt_crossfit` is the honest ceiling when repeats >= 2.

| Strategy | J/token | Saving vs fixed | 95% CI (prompt bootstrap) |
|---|---:|---:|---|
| ordinary | 1.4531 | -34.36% | [-44.44%, -19.37%] |
| global_fixed | 1.0604 | +1.95% | [-4.70%, +7.20%] |
| per_dataset | 1.0390 | +3.93% | [-1.67%, +9.50%] |
| per_prompt | 1.0086 | +6.74% | [+2.16%, +12.38%] |
| frozen_fixed | 1.0815 | +0.00% | [+0.00%, +0.00%] |
| per_prompt_crossfit | 1.0166 | +6.00% | [+0.96%, +11.88%] |

Best single configuration in hindsight: `d4_k3`.
Best per dataset: {'gsm8k': 'd4_k1', 'humaneval': 'd4_k3'}.
Per-prompt oracle choices: {'d4_k2': 5, 'd4_k4': 1, 'd4_k3': 2, 'd8_k1': 1, 'd4_k1': 2, 'd8_k3': 1, 'd12_k3': 1, 'd12_k2': 1}.

## Energy per token by configuration

| Config | J/token |
|---|---:|
| d4_k3 | 1.0604 |
| d4_k2 | 1.0815 |
| d4_k4 | 1.1012 |
| d4_k1 | 1.1518 |
| d8_k3 | 1.2176 |
| d8_k2 | 1.2260 |
| d8_k1 | 1.2365 |
| d8_k4 | 1.2540 |
| d12_k2 | 1.3036 |
| d12_k3 | 1.3264 |
| d12_k4 | 1.3289 |
| d12_k1 | 1.3500 |
| d0_k0 | 1.4531 |

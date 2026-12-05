# Oracle headroom for configuration-selecting controllers

Prompts: 3, repeats: 2, configurations: 13. Reference: `d0_k0`.

Saving is relative to the reference fixed configuration (positive = less energy).
`per_prompt` is optimistic (it picks winners on the same noisy data);
`per_prompt_crossfit` is the honest ceiling when repeats >= 2.

| Strategy | J/token | Saving vs fixed | 95% CI (prompt bootstrap) |
|---|---:|---:|---|
| ordinary | 3.0995 | +0.00% | [+0.00%, +0.00%] |
| global_fixed | 2.2661 | +26.89% | [+6.63%, +29.55%] |
| per_dataset | 2.2457 | +27.55% | [+19.18%, +30.59%] |
| per_prompt | 2.2286 | +28.10% | [+19.18%, +30.59%] |
| frozen_fixed | 3.0995 | +0.00% | [+0.00%, +0.00%] |
| per_prompt_crossfit | 2.3405 | +24.49% | [+13.34%, +30.59%] |

Best single configuration in hindsight: `d4_k2`.
Best per dataset: {'gsm8k': 'd4_k1', 'humaneval': 'd4_k2'}.
Per-prompt oracle choices: {'d4_k2': 1, 'd4_k4': 1, 'd4_k1': 1}.

## Energy per token by configuration

| Config | J/token |
|---|---:|
| d4_k2 | 2.2661 |
| d4_k3 | 2.3460 |
| d8_k3 | 2.4219 |
| d4_k1 | 2.4456 |
| d4_k4 | 2.4645 |
| d8_k4 | 2.4763 |
| d8_k2 | 2.5373 |
| d8_k1 | 2.6076 |
| d12_k2 | 2.8126 |
| d12_k3 | 2.8415 |
| d12_k1 | 2.8430 |
| d12_k4 | 2.9130 |
| d0_k0 | 3.0995 |

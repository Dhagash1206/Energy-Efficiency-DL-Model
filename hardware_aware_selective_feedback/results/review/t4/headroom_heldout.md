# Oracle headroom for configuration-selecting controllers

Prompts: 19, repeats: 2, configurations: 13. Reference: `d4_k3`.

Saving is relative to the reference fixed configuration (positive = less energy).
`per_prompt` is optimistic (it picks winners on the same noisy data);
`per_prompt_crossfit` is the honest ceiling when repeats >= 2.

| Strategy | J/token | Saving vs fixed | 95% CI (prompt bootstrap) |
|---|---:|---:|---|
| ordinary | 1.4956 | -13.14% | [-29.03%, +4.41%] |
| global_fixed | 1.2569 | +4.92% | [+0.72%, +9.28%] |
| per_dataset | 1.2245 | +7.37% | [+1.80%, +13.39%] |
| per_prompt | 1.1688 | +11.58% | [+7.74%, +15.87%] |
| frozen_fixed | 1.3219 | +0.00% | [+0.00%, +0.00%] |
| per_prompt_crossfit | 1.1770 | +10.96% | [+7.47%, +15.33%] |

Best single configuration in hindsight: `d4_k2`.
Best per dataset: {'gsm8k': 'd8_k1', 'humaneval': 'd4_k2'}.
Per-prompt oracle choices: {'d4_k2': 4, 'd4_k1': 4, 'd4_k3': 1, 'd12_k3': 2, 'd4_k4': 2, 'd8_k2': 1, 'd8_k1': 4, 'd12_k2': 1}.

## Energy per token by configuration

| Config | J/token |
|---|---:|
| d4_k2 | 1.2569 |
| d4_k1 | 1.2964 |
| d4_k3 | 1.3219 |
| d8_k1 | 1.3690 |
| d8_k2 | 1.3756 |
| d4_k4 | 1.4088 |
| d12_k1 | 1.4272 |
| d12_k2 | 1.4287 |
| d8_k3 | 1.4401 |
| d12_k3 | 1.4428 |
| d12_k4 | 1.4852 |
| d0_k0 | 1.4956 |
| d8_k4 | 1.5416 |

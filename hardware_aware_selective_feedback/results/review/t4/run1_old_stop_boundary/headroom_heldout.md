# Oracle headroom for configuration-selecting controllers

Prompts: 8, repeats: 2, configurations: 13. Reference: `d0_k0`.

Saving is relative to the reference fixed configuration (positive = less energy).
`per_prompt` is optimistic (it picks winners on the same noisy data);
`per_prompt_crossfit` is the honest ceiling when repeats >= 2.

| Strategy | J/token | Saving vs fixed | 95% CI (prompt bootstrap) |
|---|---:|---:|---|
| ordinary | 1.4291 | +0.00% | [+0.00%, +0.00%] |
| global_fixed | 1.0203 | +28.61% | [+1.75%, +35.62%] |
| per_dataset | 1.0203 | +28.61% | [+6.13%, +35.47%] |
| per_prompt | 0.9666 | +32.36% | [+15.80%, +37.78%] |
| frozen_fixed | 1.4291 | +0.00% | [+0.00%, +0.00%] |
| per_prompt_crossfit | 0.9692 | +32.18% | [+13.79%, +37.65%] |

Best single configuration in hindsight: `d4_k3`.
Best per dataset: {'humaneval': 'd4_k3'}.
Per-prompt oracle choices: {'d8_k1': 1, 'd4_k3': 2, 'd12_k4': 1, 'd4_k1': 2, 'd4_k2': 1, 'd4_k4': 1}.

## Energy per token by configuration

| Config | J/token |
|---|---:|
| d4_k3 | 1.0203 |
| d4_k4 | 1.0401 |
| d4_k2 | 1.0627 |
| d4_k1 | 1.1525 |
| d8_k2 | 1.2227 |
| d8_k3 | 1.2307 |
| d8_k4 | 1.2540 |
| d8_k1 | 1.2615 |
| d12_k2 | 1.3024 |
| d12_k3 | 1.3193 |
| d12_k1 | 1.3224 |
| d12_k4 | 1.3445 |
| d0_k0 | 1.4291 |

# H7: choosing a configuration without measuring energy on the device

Cost model with zero fitted parameters; acceptance from the sweep named on the left.

## Cost model as a decision rule (own acceptance)

| Point | Configs | MAE | Spearman | Model's pick | Measured best | Regret |
|---|---:|---:|---:|---|---|---:|
| T4 1B | 12 | 0.036 | 0.94 | d4_k2 | d4_k3 | 0.4% |
| Arc iGPU 1B | 12 | 0.035 | 0.98 | d4_k3 | d4_k2 | 0.5% |
| CPU 1B | 6 | 0.168 | 0.60 | d4_k2 | d4_k3 | 0.8% |
| RTX 4060 1B | 12 | 0.030 | 0.98 | d4_k2 | d4_k2 | 0.0% |
| T4 Llama2-7B | 7 | 0.017 | 1.00 | d4_k3 | d4_k3 | 0.0% |
| T4 CodeLlama-7B | 9 | 0.028 | 1.00 | d4_k3 | d4_k3 | 0.0% |

## Transfer: acceptance from one device, energy ratios predicted on another (post hoc)

| Source -> target | Configs | MAE | Spearman | Pick | Measured best | Regret |
|---|---:|---:|---:|---|---|---:|
| T4 1B -> Arc iGPU 1B | 12 | 0.032 | 0.99 | d4_k2 | d4_k2 | 0.0% |
| T4 1B -> CPU 1B | 6 | 0.219 | 0.77 | d4_k2 | d4_k3 | 0.8% |
| T4 1B -> RTX 4060 1B | 12 | 0.033 | 0.99 | d4_k2 | d4_k2 | 0.0% |
| Arc iGPU 1B -> T4 1B | 12 | 0.023 | 0.95 | d4_k3 | d4_k3 | 0.0% |
| Arc iGPU 1B -> CPU 1B | 6 | 0.239 | 0.94 | d4_k3 | d4_k3 | 0.0% |
| Arc iGPU 1B -> RTX 4060 1B | 12 | 0.023 | 0.97 | d4_k3 | d4_k2 | 2.6% |
| CPU 1B -> T4 1B | 6 | 0.080 | 0.77 | d4_k2 | d4_k3 | 0.4% |
| CPU 1B -> Arc iGPU 1B | 6 | 0.040 | 0.94 | d4_k2 | d4_k2 | 0.0% |
| CPU 1B -> RTX 4060 1B | 6 | 0.082 | 0.94 | d4_k2 | d4_k2 | 0.0% |
| RTX 4060 1B -> T4 1B | 12 | 0.033 | 0.94 | d4_k2 | d4_k3 | 0.4% |
| RTX 4060 1B -> Arc iGPU 1B | 12 | 0.031 | 0.97 | d4_k2 | d4_k2 | 0.0% |
| RTX 4060 1B -> CPU 1B | 6 | 0.219 | 0.77 | d4_k2 | d4_k3 | 0.8% |

## Why measured tokens per cycle (not the i.i.d. formula)

| Point | Mean relative error of (1-a^(k+1))/(1-a) | Max abs error |
|---|---:|---:|
| T4 1B | -10.7% | 32.2% |
| Arc iGPU 1B | -10.2% | 33.5% |
| CPU 1B | -8.2% | 22.6% |
| RTX 4060 1B | -10.8% | 32.4% |
| T4 Llama2-7B | -14.7% | 28.9% |
| T4 CodeLlama-7B | -18.2% | 35.5% |

# Phase 0: Llama2-7B on the T4, ordinary through the model's own forward/cache

Prompts: 16; bootstraps: 1000.

## J/token of every configuration (all, including filtered)

| Config | J/token | vs ordinary (95% CI) | Latency s/token | Mismatches | Mismatch prompts |
|---|---|---|---|---|---|
| d4_k3 | 2.4969 | 0.535 (0.477-0.627) | 0.0375 | 0 | - |
| d8_k4 | 2.6611 | 0.570 (0.498-0.711) | 0.0396 | 0 | - |
| d8_k3 | 2.6715 | 0.572 (0.518-0.673) | 0.0399 | 0 | - |
| d8_k2 | 2.8304 | 0.606 (0.569-0.676) | 0.0425 | 0 | - |
| d12_k3 | 2.9434 | 0.630 (0.584-0.720) | 0.0437 | 1 | gsm8k-train-6980 |
| d16_k3 | 3.2587 | 0.698 (0.662-0.774) | 0.0484 | 0 | - |
| d24_k3 | 3.9745 | 0.851 (0.825-0.902) | 0.0588 | 0 | - |
| d0_k0 | 4.6699 | 1.000 (1.000-1.000) | 0.0690 | 0 | - |

## Mismatches by configuration and prompt

| Config | Prompt | Mismatched repeats | Explained by margin |
|---|---|---|---|
| d12_k3 | gsm8k-train-6980 | 1/1 | no |

## Selection by admission rule

| Rule | Full-sample winner | Bootstrap top (share) | Decision |
|---|---|---|---|
| strict | d4_k3 | d4_k3 (0.89) | d4_k3 |
| margin | d4_k3 | d4_k3 (0.89) | d4_k3 |
| unfiltered | d4_k3 | d4_k3 (0.89) | d4_k3 |

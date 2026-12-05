# Phase 0: Intel Arc iGPU sweep

Prompts: 16; bootstraps: 1000.

## J/token of every configuration (all, including filtered)

| Config | J/token | vs ordinary (95% CI) | Latency s/token | Mismatches | Mismatch prompts |
|---|---|---|---|---|---|
| d4_k2 | 2.2482 | 0.748 (0.715-0.815) | 0.1363 | 8 | HumanEval/107, gsm8k-train-5876, gsm8k-train-6069, gsm8k-train-6323 |
| d4_k3 | 2.2604 | 0.752 (0.700-0.870) | 0.1370 | 16 | HumanEval/107, HumanEval/3, HumanEval/36, HumanEval/50, gsm8k-train-4730, gsm8k-train-5876, gsm8k-train-6069, gsm8k-train-6323 |
| d4_k1 | 2.4517 | 0.816 (0.787-0.861) | 0.1484 | 10 | HumanEval/107, gsm8k-train-5876, gsm8k-train-6069, gsm8k-train-793, gsm8k-train-816 |
| d4_k4 | 2.5631 | 0.853 (0.751-1.069) | 0.1553 | 10 | HumanEval/107, gsm8k-train-5876, gsm8k-train-6069, gsm8k-train-6980, gsm8k-train-793 |
| d8_k1 | 2.6404 | 0.879 (0.839-0.936) | 0.1601 | 8 | HumanEval/3, gsm8k-train-5876, gsm8k-train-6069, gsm8k-train-816 |
| d8_k2 | 2.6480 | 0.881 (0.834-0.973) | 0.1606 | 12 | HumanEval/107, HumanEval/124, gsm8k-train-4730, gsm8k-train-5876, gsm8k-train-6069, gsm8k-train-6323 |
| d8_k4 | 2.6860 | 0.894 (0.808-1.063) | 0.1628 | 8 | HumanEval/124, gsm8k-train-5876, gsm8k-train-6069, gsm8k-train-6323 |
| d8_k3 | 2.7509 | 0.915 (0.838-1.087) | 0.1667 | 12 | HumanEval/107, HumanEval/37, HumanEval/50, gsm8k-train-5876, gsm8k-train-6069, gsm8k-train-6980 |
| d12_k1 | 2.9307 | 0.975 (0.937-1.030) | 0.1775 | 6 | HumanEval/50, gsm8k-train-5876, gsm8k-train-6069 |
| d12_k2 | 2.9358 | 0.977 (0.936-1.039) | 0.1777 | 4 | gsm8k-train-5876, gsm8k-train-6069 |
| d12_k3 | 3.0031 | 0.999 (0.947-1.070) | 0.1821 | 6 | HumanEval/50, gsm8k-train-5876, gsm8k-train-6069 |
| d0_k0 | 3.0050 | 1.000 (1.000-1.000) | 0.1821 | 0 | - |
| d12_k4 | 3.0291 | 1.008 (0.956-1.093) | 0.1837 | 2 | gsm8k-train-6069 |

## Mismatches by configuration and prompt

| Config | Prompt | Mismatched repeats | Explained by margin |
|---|---|---|---|
| d12_k1 | HumanEval/50 | 2/2 | yes |
| d12_k1 | gsm8k-train-5876 | 2/2 | yes |
| d12_k1 | gsm8k-train-6069 | 2/2 | yes |
| d12_k2 | gsm8k-train-5876 | 2/2 | yes |
| d12_k2 | gsm8k-train-6069 | 2/2 | yes |
| d12_k3 | HumanEval/50 | 2/2 | yes |
| d12_k3 | gsm8k-train-5876 | 2/2 | yes |
| d12_k3 | gsm8k-train-6069 | 2/2 | yes |
| d12_k4 | gsm8k-train-6069 | 2/2 | yes |
| d4_k1 | HumanEval/107 | 2/2 | yes |
| d4_k1 | gsm8k-train-5876 | 2/2 | yes |
| d4_k1 | gsm8k-train-6069 | 2/2 | yes |
| d4_k1 | gsm8k-train-793 | 2/2 | yes |
| d4_k1 | gsm8k-train-816 | 2/2 | yes |
| d4_k2 | HumanEval/107 | 2/2 | yes |
| d4_k2 | gsm8k-train-5876 | 2/2 | yes |
| d4_k2 | gsm8k-train-6069 | 2/2 | yes |
| d4_k2 | gsm8k-train-6323 | 2/2 | yes |
| d4_k3 | HumanEval/107 | 2/2 | yes |
| d4_k3 | HumanEval/3 | 2/2 | yes |
| d4_k3 | HumanEval/36 | 2/2 | yes |
| d4_k3 | HumanEval/50 | 2/2 | yes |
| d4_k3 | gsm8k-train-4730 | 2/2 | yes |
| d4_k3 | gsm8k-train-5876 | 2/2 | yes |
| d4_k3 | gsm8k-train-6069 | 2/2 | yes |
| d4_k3 | gsm8k-train-6323 | 2/2 | yes |
| d4_k4 | HumanEval/107 | 2/2 | yes |
| d4_k4 | gsm8k-train-5876 | 2/2 | yes |
| d4_k4 | gsm8k-train-6069 | 2/2 | yes |
| d4_k4 | gsm8k-train-6980 | 2/2 | yes |
| d4_k4 | gsm8k-train-793 | 2/2 | yes |
| d8_k1 | HumanEval/3 | 2/2 | yes |
| d8_k1 | gsm8k-train-5876 | 2/2 | yes |
| d8_k1 | gsm8k-train-6069 | 2/2 | yes |
| d8_k1 | gsm8k-train-816 | 2/2 | no |
| d8_k2 | HumanEval/107 | 2/2 | yes |
| d8_k2 | HumanEval/124 | 2/2 | yes |
| d8_k2 | gsm8k-train-4730 | 2/2 | yes |
| d8_k2 | gsm8k-train-5876 | 2/2 | yes |
| d8_k2 | gsm8k-train-6069 | 2/2 | yes |
| d8_k2 | gsm8k-train-6323 | 2/2 | yes |
| d8_k3 | HumanEval/107 | 2/2 | yes |
| d8_k3 | HumanEval/37 | 2/2 | yes |
| d8_k3 | HumanEval/50 | 2/2 | yes |
| d8_k3 | gsm8k-train-5876 | 2/2 | yes |
| d8_k3 | gsm8k-train-6069 | 2/2 | yes |
| d8_k3 | gsm8k-train-6980 | 2/2 | yes |
| d8_k4 | HumanEval/124 | 2/2 | yes |
| d8_k4 | gsm8k-train-5876 | 2/2 | yes |
| d8_k4 | gsm8k-train-6069 | 2/2 | yes |
| d8_k4 | gsm8k-train-6323 | 2/2 | yes |

## Selection by admission rule

| Rule | Full-sample winner | Bootstrap top (share) | Decision |
|---|---|---|---|
| strict | d0_k0 | d0_k0 (0.81) | d0_k0 |
| margin | d4_k2 | d4_k2 (0.61) | d4_k2 |
| unfiltered | d4_k2 | d4_k2 (0.61) | d4_k2 |

## Micro calibration vs sweep (same rule)

Micro predicted **d4_k2** from 23 requests (6844.3 J).

| Rule | Sweep winner | Prediction admissible | Used | Relative regret |
|---|---|---|---|---|
| strict | d0_k0 | False | d0_k0 | 0.0 % |
| margin | d4_k2 | True | d4_k2 | 0.0 % |
| unfiltered | d4_k2 | True | d4_k2 | 0.0 % |

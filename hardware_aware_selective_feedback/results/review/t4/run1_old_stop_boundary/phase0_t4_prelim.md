# Phase 0: Tesla T4 sweep (pre-margins)

Prompts: 16; bootstraps: 1000.

## J/token of every configuration (all, including filtered)

| Config | J/token | vs ordinary (95% CI) | Latency s/token | Mismatches | Mismatch prompts |
|---|---|---|---|---|---|
| d4_k3 | 0.9917 | 0.731 (0.664-0.851) | 0.0150 | 6 | HumanEval/133, HumanEval/50, gsm8k-train-3349 |
| d4_k2 | 1.0008 | 0.738 (0.695-0.810) | 0.0150 | 4 | HumanEval/3, gsm8k-train-3349 |
| d4_k4 | 1.0115 | 0.745 (0.670-0.892) | 0.0154 | 8 | HumanEval/133, HumanEval/3, HumanEval/50, gsm8k-train-3349 |
| d4_k1 | 1.0680 | 0.787 (0.763-0.832) | 0.0161 | 4 | HumanEval/50, gsm8k-train-3349 |
| d8_k3 | 1.1387 | 0.839 (0.775-0.944) | 0.0173 | 10 | HumanEval/133, HumanEval/50, gsm8k-train-3349, gsm8k-train-4730, gsm8k-train-6980 |
| d8_k2 | 1.1404 | 0.840 (0.796-0.921) | 0.0172 | 4 | HumanEval/133, HumanEval/50 |
| d8_k1 | 1.1666 | 0.860 (0.837-0.902) | 0.0175 | 4 | HumanEval/50, gsm8k-train-4730 |
| d8_k4 | 1.1788 | 0.869 (0.785-1.016) | 0.0177 | 12 | HumanEval/133, HumanEval/3, HumanEval/50, gsm8k-train-3349, gsm8k-train-4730, gsm8k-train-6980 |
| d12_k2 | 1.2242 | 0.902 (0.877-0.947) | 0.0185 | 8 | HumanEval/50, gsm8k-train-6323, gsm8k-train-793, gsm8k-train-816 |
| d12_k3 | 1.2397 | 0.914 (0.873-0.974) | 0.0187 | 18 | HumanEval/133, HumanEval/3, HumanEval/50, gsm8k-train-3349, gsm8k-train-4730, gsm8k-train-5876, gsm8k-train-6980, gsm8k-train-793, gsm8k-train-816 |
| d12_k1 | 1.2638 | 0.931 (0.909-0.970) | 0.0190 | 10 | HumanEval/133, HumanEval/3, HumanEval/50, gsm8k-train-4730, gsm8k-train-5876 |
| d12_k4 | 1.2646 | 0.932 (0.876-1.021) | 0.0190 | 16 | HumanEval/50, gsm8k-train-3349, gsm8k-train-4730, gsm8k-train-5876, gsm8k-train-6323, gsm8k-train-6980, gsm8k-train-793, gsm8k-train-816 |
| d0_k0 | 1.3570 | 1.000 (1.000-1.000) | 0.0204 | 0 | - |

## Mismatches by configuration and prompt

| Config | Prompt | Mismatched repeats | Explained by margin |
|---|---|---|---|
| d12_k1 | HumanEval/133 | 2/2 | no |
| d12_k1 | HumanEval/3 | 2/2 | no |
| d12_k1 | HumanEval/50 | 2/2 | no |
| d12_k1 | gsm8k-train-4730 | 2/2 | no |
| d12_k1 | gsm8k-train-5876 | 2/2 | no |
| d12_k2 | HumanEval/50 | 2/2 | no |
| d12_k2 | gsm8k-train-6323 | 2/2 | no |
| d12_k2 | gsm8k-train-793 | 2/2 | no |
| d12_k2 | gsm8k-train-816 | 2/2 | no |
| d12_k3 | HumanEval/133 | 2/2 | no |
| d12_k3 | HumanEval/3 | 2/2 | no |
| d12_k3 | HumanEval/50 | 2/2 | no |
| d12_k3 | gsm8k-train-3349 | 2/2 | no |
| d12_k3 | gsm8k-train-4730 | 2/2 | no |
| d12_k3 | gsm8k-train-5876 | 2/2 | no |
| d12_k3 | gsm8k-train-6980 | 2/2 | no |
| d12_k3 | gsm8k-train-793 | 2/2 | no |
| d12_k3 | gsm8k-train-816 | 2/2 | no |
| d12_k4 | HumanEval/50 | 2/2 | no |
| d12_k4 | gsm8k-train-3349 | 2/2 | no |
| d12_k4 | gsm8k-train-4730 | 2/2 | no |
| d12_k4 | gsm8k-train-5876 | 2/2 | no |
| d12_k4 | gsm8k-train-6323 | 2/2 | no |
| d12_k4 | gsm8k-train-6980 | 2/2 | no |
| d12_k4 | gsm8k-train-793 | 2/2 | no |
| d12_k4 | gsm8k-train-816 | 2/2 | no |
| d4_k1 | HumanEval/50 | 2/2 | no |
| d4_k1 | gsm8k-train-3349 | 2/2 | no |
| d4_k2 | HumanEval/3 | 2/2 | no |
| d4_k2 | gsm8k-train-3349 | 2/2 | no |
| d4_k3 | HumanEval/133 | 2/2 | no |
| d4_k3 | HumanEval/50 | 2/2 | no |
| d4_k3 | gsm8k-train-3349 | 2/2 | no |
| d4_k4 | HumanEval/133 | 2/2 | no |
| d4_k4 | HumanEval/3 | 2/2 | no |
| d4_k4 | HumanEval/50 | 2/2 | no |
| d4_k4 | gsm8k-train-3349 | 2/2 | no |
| d8_k1 | HumanEval/50 | 2/2 | no |
| d8_k1 | gsm8k-train-4730 | 2/2 | no |
| d8_k2 | HumanEval/133 | 2/2 | no |
| d8_k2 | HumanEval/50 | 2/2 | no |
| d8_k3 | HumanEval/133 | 2/2 | no |
| d8_k3 | HumanEval/50 | 2/2 | no |
| d8_k3 | gsm8k-train-3349 | 2/2 | no |
| d8_k3 | gsm8k-train-4730 | 2/2 | no |
| d8_k3 | gsm8k-train-6980 | 2/2 | no |
| d8_k4 | HumanEval/133 | 2/2 | no |
| d8_k4 | HumanEval/3 | 2/2 | no |
| d8_k4 | HumanEval/50 | 2/2 | no |
| d8_k4 | gsm8k-train-3349 | 2/2 | no |
| d8_k4 | gsm8k-train-4730 | 2/2 | no |
| d8_k4 | gsm8k-train-6980 | 2/2 | no |

## Selection by admission rule

| Rule | Full-sample winner | Bootstrap top (share) | Decision |
|---|---|---|---|
| strict | d0_k0 | d0_k0 (0.66) | d0_k0 |
| margin | d0_k0 | d0_k0 (0.66) | d0_k0 |
| unfiltered | d4_k3 | d4_k3 (0.59) | d4_k3 (unstable: top share 0.59 < 0.60; tie reported) |

## Micro calibration vs sweep (same rule)

Micro predicted **d4_k2** from 27 requests (3443.6 J).

| Rule | Sweep winner | Prediction admissible | Used | Relative regret |
|---|---|---|---|---|
| strict | d0_k0 | False | d0_k0 | 0.0 % |
| margin | d0_k0 | False | d0_k0 | 0.0 % |
| unfiltered | d4_k3 | True | d4_k2 | 0.9 % |

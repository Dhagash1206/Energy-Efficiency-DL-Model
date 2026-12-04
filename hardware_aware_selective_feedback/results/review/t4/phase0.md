# Phase 0: Tesla T4 sweep

Prompts: 16; bootstraps: 1000.

## J/token of every configuration (all, including filtered)

| Config | J/token | vs ordinary (95% CI) | Latency s/token | Mismatches | Mismatch prompts |
|---|---|---|---|---|---|
| d4_k3 | 1.0509 | 0.724 (0.657-0.838) | 0.0155 | 2 | HumanEval/50 |
| d4_k2 | 1.0556 | 0.727 (0.687-0.798) | 0.0156 | 0 | - |
| d4_k4 | 1.0814 | 0.745 (0.667-0.891) | 0.0159 | 2 | HumanEval/50 |
| d4_k1 | 1.1382 | 0.784 (0.759-0.830) | 0.0167 | 0 | - |
| d8_k2 | 1.2070 | 0.831 (0.789-0.910) | 0.0179 | 2 | HumanEval/50 |
| d8_k3 | 1.2198 | 0.840 (0.775-0.948) | 0.0180 | 4 | HumanEval/50, gsm8k-train-6980 |
| d8_k1 | 1.2348 | 0.850 (0.831-0.890) | 0.0181 | 2 | HumanEval/50 |
| d8_k4 | 1.2526 | 0.863 (0.783-1.009) | 0.0185 | 4 | HumanEval/50, gsm8k-train-6980 |
| d12_k2 | 1.3006 | 0.896 (0.872-0.942) | 0.0191 | 2 | HumanEval/50 |
| d12_k3 | 1.3298 | 0.916 (0.875-0.977) | 0.0195 | 2 | gsm8k-train-6980 |
| d12_k4 | 1.3382 | 0.922 (0.869-1.003) | 0.0197 | 2 | gsm8k-train-6980 |
| d12_k1 | 1.3431 | 0.925 (0.906-0.965) | 0.0196 | 2 | HumanEval/50 |
| d0_k0 | 1.4521 | 1.000 (1.000-1.000) | 0.0212 | 0 | - |

## Mismatches by configuration and prompt

| Config | Prompt | Mismatched repeats | Explained by margin |
|---|---|---|---|
| d12_k1 | HumanEval/50 | 2/2 | yes |
| d12_k2 | HumanEval/50 | 2/2 | yes |
| d12_k3 | gsm8k-train-6980 | 2/2 | yes |
| d12_k4 | gsm8k-train-6980 | 2/2 | yes |
| d4_k3 | HumanEval/50 | 2/2 | yes |
| d4_k4 | HumanEval/50 | 2/2 | yes |
| d8_k1 | HumanEval/50 | 2/2 | yes |
| d8_k2 | HumanEval/50 | 2/2 | yes |
| d8_k3 | HumanEval/50 | 2/2 | yes |
| d8_k3 | gsm8k-train-6980 | 2/2 | yes |
| d8_k4 | HumanEval/50 | 2/2 | yes |
| d8_k4 | gsm8k-train-6980 | 2/2 | yes |

## Selection by admission rule

| Rule | Full-sample winner | Bootstrap top (share) | Decision |
|---|---|---|---|
| strict | d4_k2 | d4_k2 (0.78) | d4_k2 |
| margin | d4_k3 | d4_k3 (0.55) | d4_k3 (unstable: top share 0.55 < 0.60; tie reported) |
| unfiltered | d4_k3 | d4_k3 (0.55) | d4_k3 (unstable: top share 0.55 < 0.60; tie reported) |

## Micro calibration vs sweep (same rule)

Micro predicted **d4_k2** from 33 requests (3699.9 J).

| Rule | Sweep winner | Prediction admissible | Used | Relative regret |
|---|---|---|---|---|
| strict | d4_k2 | True | d4_k2 | 0.0 % |
| margin | d4_k3 | True | d4_k2 | 0.4 % |
| unfiltered | d4_k3 | True | d4_k2 | 0.4 % |

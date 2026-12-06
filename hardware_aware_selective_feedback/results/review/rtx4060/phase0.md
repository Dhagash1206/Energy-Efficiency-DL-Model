# Phase 0: RTX 4060 Laptop sweep

Prompts: 16; bootstraps: 1000.

## J/token of every configuration (all, including filtered)

| Config | J/token | vs ordinary (95% CI) | Latency s/token | Mismatches | Mismatch prompts |
|---|---|---|---|---|---|
| d4_k2 | 0.8408 | 0.721 (0.665-0.803) | 0.0178 | 3 | HumanEval/50 |
| d4_k3 | 0.8628 | 0.739 (0.673-0.850) | 0.0161 | 0 | - |
| d4_k1 | 0.8755 | 0.750 (0.713-0.806) | 0.0164 | 3 | HumanEval/50 |
| d4_k4 | 0.8797 | 0.754 (0.671-0.905) | 0.0181 | 0 | - |
| d8_k1 | 0.9549 | 0.818 (0.790-0.856) | 0.0207 | 6 | HumanEval/50, gsm8k-train-6980 |
| d8_k2 | 0.9778 | 0.838 (0.800-0.897) | 0.0206 | 6 | HumanEval/50, gsm8k-train-6980 |
| d8_k3 | 0.9822 | 0.842 (0.796-0.919) | 0.0196 | 3 | HumanEval/50 |
| d8_k4 | 1.0230 | 0.877 (0.810-0.998) | 0.0197 | 3 | HumanEval/50 |
| d12_k1 | 1.0517 | 0.901 (0.883-0.922) | 0.0215 | 6 | HumanEval/50, gsm8k-train-6980 |
| d12_k2 | 1.0851 | 0.930 (0.901-0.971) | 0.0205 | 6 | HumanEval/50, gsm8k-train-6980 |
| d12_k4 | 1.0916 | 0.936 (0.885-1.002) | 0.0230 | 6 | HumanEval/50, gsm8k-train-6980 |
| d12_k3 | 1.1116 | 0.953 (0.903-1.015) | 0.0219 | 6 | HumanEval/50, gsm8k-train-6980 |
| d0_k0 | 1.1669 | 1.000 (1.000-1.000) | 0.0238 | 6 | HumanEval/50, gsm8k-train-6980 |

## Mismatches by configuration and prompt

| Config | Prompt | Mismatched repeats | Explained by margin |
|---|---|---|---|
| d0_k0 | HumanEval/50 | 3/3 | yes |
| d0_k0 | gsm8k-train-6980 | 3/3 | yes |
| d12_k1 | HumanEval/50 | 3/3 | yes |
| d12_k1 | gsm8k-train-6980 | 3/3 | yes |
| d12_k2 | HumanEval/50 | 3/3 | yes |
| d12_k2 | gsm8k-train-6980 | 3/3 | yes |
| d12_k3 | HumanEval/50 | 3/3 | yes |
| d12_k3 | gsm8k-train-6980 | 3/3 | yes |
| d12_k4 | HumanEval/50 | 3/3 | yes |
| d12_k4 | gsm8k-train-6980 | 3/3 | yes |
| d4_k1 | HumanEval/50 | 3/3 | yes |
| d4_k2 | HumanEval/50 | 3/3 | yes |
| d8_k1 | HumanEval/50 | 3/3 | yes |
| d8_k1 | gsm8k-train-6980 | 3/3 | yes |
| d8_k2 | HumanEval/50 | 3/3 | yes |
| d8_k2 | gsm8k-train-6980 | 3/3 | yes |
| d8_k3 | HumanEval/50 | 3/3 | yes |
| d8_k4 | HumanEval/50 | 3/3 | yes |

## Selection by admission rule

| Rule | Full-sample winner | Bootstrap top (share) | Decision |
|---|---|---|---|
| strict | d4_k3 | d4_k3 (0.57) | d4_k3 (unstable: top share 0.57 < 0.60; tie reported) |
| margin | d4_k2 | d4_k2 (0.88) | d4_k2 |
| unfiltered | d4_k2 | d4_k2 (0.88) | d4_k2 |

## Micro calibration vs sweep (same rule)

Micro predicted **d4_k2** from 31 requests (2997.6 J).

| Rule | Sweep winner | Prediction admissible | Used | Relative regret |
|---|---|---|---|---|
| strict | d4_k3 | False | d0_k0 | 35.2 % |
| margin | d4_k2 | True | d4_k2 | 0.0 % |
| unfiltered | d4_k2 | True | d4_k2 | 0.0 % |

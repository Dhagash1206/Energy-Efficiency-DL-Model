# Phase 0: CodeLlama-7B LayerSkip on the T4, lean ordinary baseline

Prompts: 16; bootstraps: 1000.

## J/token of every configuration (all, including filtered)

| Config | J/token | vs ordinary (95% CI) | Latency s/token | Mismatches | Mismatch prompts |
|---|---|---|---|---|---|
| d4_k3 | 2.5728 | 0.602 (0.502-0.736) | 0.0384 | 1 | gsm8k-train-5876 |
| d4_k4 | 2.6044 | 0.610 (0.496-0.760) | 0.0388 | 1 | gsm8k-train-5876 |
| d4_k2 | 2.6810 | 0.628 (0.556-0.720) | 0.0400 | 1 | gsm8k-train-5876 |
| d8_k3 | 2.7009 | 0.632 (0.556-0.732) | 0.0406 | 1 | gsm8k-train-5876 |
| d8_k4 | 2.7529 | 0.644 (0.554-0.769) | 0.0411 | 1 | gsm8k-train-5876 |
| d8_k2 | 2.8034 | 0.656 (0.607-0.721) | 0.0420 | 2 | gsm8k-train-5876, gsm8k-train-6980 |
| d12_k3 | 3.0696 | 0.719 (0.644-0.818) | 0.0458 | 2 | gsm8k-train-5876, gsm8k-train-6980 |
| d16_k3 | 3.2822 | 0.768 (0.708-0.847) | 0.0488 | 2 | gsm8k-train-5876, gsm8k-train-6980 |
| d24_k3 | 3.8187 | 0.894 (0.863-0.943) | 0.0567 | 1 | gsm8k-train-5876 |
| d0_k0 | 4.2715 | 1.000 (1.000-1.000) | 0.0632 | 0 | - |

## Mismatches by configuration and prompt

| Config | Prompt | Mismatched repeats | Explained by margin |
|---|---|---|---|
| d12_k3 | gsm8k-train-5876 | 1/1 | no |
| d12_k3 | gsm8k-train-6980 | 1/1 | no |
| d16_k3 | gsm8k-train-5876 | 1/1 | no |
| d16_k3 | gsm8k-train-6980 | 1/1 | no |
| d24_k3 | gsm8k-train-5876 | 1/1 | no |
| d4_k2 | gsm8k-train-5876 | 1/1 | no |
| d4_k3 | gsm8k-train-5876 | 1/1 | no |
| d4_k4 | gsm8k-train-5876 | 1/1 | no |
| d8_k2 | gsm8k-train-5876 | 1/1 | no |
| d8_k2 | gsm8k-train-6980 | 1/1 | no |
| d8_k3 | gsm8k-train-5876 | 1/1 | no |
| d8_k4 | gsm8k-train-5876 | 1/1 | no |

## Selection by admission rule

| Rule | Full-sample winner | Bootstrap top (share) | Decision |
|---|---|---|---|
| strict | d0_k0 | d0_k0 (0.66) | d0_k0 |
| margin | d0_k0 | d0_k0 (0.66) | d0_k0 |
| unfiltered | d4_k3 | d4_k3 (0.68) | d4_k3 |

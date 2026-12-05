# Phase 0: Llama2-7B on the T4

Prompts: 16; bootstraps: 1000.

## J/token of every configuration (all, including filtered)

| Config | J/token | vs ordinary (95% CI) | Latency s/token | Mismatches | Mismatch prompts |
|---|---|---|---|---|---|
| d4_k3 | 2.6862 | 0.235 (0.207-0.280) | 0.0412 | 0 | - |
| d8_k3 | 3.0113 | 0.264 (0.235-0.320) | 0.0463 | 0 | - |
| d8_k2 | 3.0903 | 0.271 (0.253-0.305) | 0.0473 | 0 | - |
| d8_k4 | 3.1488 | 0.276 (0.238-0.357) | 0.0488 | 0 | - |
| d12_k3 | 3.5858 | 0.314 (0.286-0.369) | 0.0559 | 1 | gsm8k-train-6980 |
| d16_k3 | 4.8871 | 0.428 (0.402-0.483) | 0.0791 | 0 | - |
| d24_k3 | 7.4536 | 0.653 (0.620-0.718) | 0.1246 | 0 | - |
| d0_k0 | 11.4124 | 1.000 (1.000-1.000) | 0.1981 | 0 | - |

## Mismatches by configuration and prompt

| Config | Prompt | Mismatched repeats | Explained by margin |
|---|---|---|---|
| d12_k3 | gsm8k-train-6980 | 1/1 | no |

## Selection by admission rule

| Rule | Full-sample winner | Bootstrap top (share) | Decision |
|---|---|---|---|
| strict | d4_k3 | d4_k3 (1.00) | d4_k3 |
| margin | d4_k3 | d4_k3 (1.00) | d4_k3 |
| unfiltered | d4_k3 | d4_k3 (1.00) | d4_k3 |

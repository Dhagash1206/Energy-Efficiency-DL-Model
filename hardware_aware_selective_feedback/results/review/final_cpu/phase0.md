# Phase 0: Intel Core Ultra CPU sweep

Prompts: 12; bootstraps: 1000.

## J/token of every configuration (all, including filtered)

| Config | J/token | vs ordinary (95% CI) | Latency s/token | Mismatches | Mismatch prompts |
|---|---|---|---|---|---|
| d4_k3 | 3.8516 | 0.996 (0.908-1.096) | 0.2372 | 0 | - |
| d0_k0 | 3.8688 | 1.000 (1.000-1.000) | 0.2389 | 0 | - |
| d4_k2 | 3.8822 | 1.003 (0.938-1.092) | 0.2381 | 0 | - |
| d8_k2 | 4.1217 | 1.065 (0.966-1.147) | 0.2527 | 0 | - |
| d4_k1 | 4.1444 | 1.071 (1.023-1.135) | 0.2566 | 0 | - |
| d8_k1 | 4.1819 | 1.081 (1.003-1.140) | 0.2566 | 0 | - |
| d12_k3 | 4.2598 | 1.101 (1.003-1.173) | 0.2624 | 0 | - |

## Mismatches by configuration and prompt

None.

## Selection by admission rule

| Rule | Full-sample winner | Bootstrap top (share) | Decision |
|---|---|---|---|
| strict | d4_k3 | d0_k0 (0.41) | d4_k3 (unstable: top share 0.41 < 0.60; tie reported) |
| margin | d4_k3 | d0_k0 (0.41) | d4_k3 (unstable: top share 0.41 < 0.60; tie reported) |
| unfiltered | d4_k3 | d0_k0 (0.41) | d4_k3 (unstable: top share 0.41 < 0.60; tie reported) |

## Micro calibration vs sweep (same rule)

Micro predicted **d4_k1** from 36 requests (8765.2 J).

| Rule | Sweep winner | Prediction admissible | Used | Relative regret |
|---|---|---|---|---|
| strict | d4_k3 | True | d4_k1 | 7.6 % |
| margin | d4_k3 | True | d4_k1 | 7.6 % |
| unfiltered | d4_k3 | True | d4_k1 | 7.6 % |

# Phase 0: Tesla T4 FP32

Prompts: 16; bootstraps: 1000.

## J/token of every configuration (all, including filtered)

| Config | J/token | vs ordinary (95% CI) | Latency s/token | Mismatches | Mismatch prompts |
|---|---|---|---|---|---|
| d4_k3 | 1.4284 | 0.818 (0.749-0.938) | 0.0213 | 0 | - |
| d4_k4 | 1.5414 | 0.883 (0.797-1.036) | 0.0232 | 0 | - |
| d8_k3 | 1.5476 | 0.887 (0.826-0.982) | 0.0231 | 0 | - |
| d8_k1 | 1.5793 | 0.905 (0.882-0.943) | 0.0233 | 0 | - |
| d8_k2 | 1.5929 | 0.913 (0.870-0.984) | 0.0236 | 0 | - |
| d12_k2 | 1.6369 | 0.938 (0.916-0.977) | 0.0242 | 0 | - |
| d12_k3 | 1.6425 | 0.941 (0.899-1.001) | 0.0245 | 0 | - |
| d12_k1 | 1.6534 | 0.947 (0.934-0.969) | 0.0245 | 0 | - |
| d8_k4 | 1.6746 | 0.959 (0.875-1.106) | 0.0249 | 0 | - |
| d12_k4 | 1.7187 | 0.985 (0.932-1.071) | 0.0255 | 0 | - |
| d0_k0 | 1.7455 | 1.000 (1.000-1.000) | 0.0258 | 0 | - |

## Mismatches by configuration and prompt

None.

## Selection by admission rule

| Rule | Full-sample winner | Bootstrap top (share) | Decision |
|---|---|---|---|
| strict | d4_k3 | d4_k3 (0.97) | d4_k3 |
| margin | d4_k3 | d4_k3 (0.97) | d4_k3 |
| unfiltered | d4_k3 | d4_k3 (0.97) | d4_k3 |

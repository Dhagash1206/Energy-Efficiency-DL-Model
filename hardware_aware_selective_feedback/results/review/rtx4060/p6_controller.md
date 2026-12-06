# Phase P6: Controller Ablation Study & Economic Probe Analysis

- **Adaptive Beats Fixed Baseline:** `False`
- **Deployment Recommendation:** Retain the development-selected fixed baseline as deployment choice; adaptive selector overhead exceeds its benefit.
- **Probe Purchase Justified Economically:** `False`

## Controller Comparisons

| Controller | Runs | Energy (J/token) | Latency (s/token) | Greedy Mismatches |
|---|---:|---:|---:|---:|
| `fixed` | 120 | 1.034883 | 0.017697 | 8 |
| `frozen_context` | 120 | 1.224152 | 0.020997 | 6 |
| `bandit` | 120 | 1.265844 | 0.022143 | 4 |
| `adaptive` | 120 | 1.273939 | 0.022403 | 4 |
| `ordinary` | 120 | 1.264249 | 0.022187 | 4 |
| `never_observe` | 120 | 1.213803 | 0.020962 | 6 |
| `selected_observe` | 120 | 1.365531 | 0.022998 | 6 |
| `always_observe` | 120 | 1.415625 | 0.023884 | 6 |

## Economic Probe Decision Rule

- **Selected-observer probe cost (median paired delta):** 10.605500000000003 J/request
- **All-observer probe cost (median paired delta):** 11.238999999999997 J/request
- **Controller decision cost:** 0.3017 J/request (ledger overhead seconds x mean adaptive board power (estimate))
- **Adaptive minus fixed:** +17.8256 J/request
- **Measured Probe Hurdle Cost:** 10.9082 J
- **Expected Future Benefit:** -178.2560 J
- **Net Expected Gain:** -189.1641 J
- **Economic Decision:** `REJECT PROBES`

# Phase P6: Controller Ablation Study & Economic Probe Analysis

- **Adaptive Beats Fixed Baseline:** `False`
- **Deployment Recommendation:** Retain the development-selected fixed baseline as deployment choice; adaptive selector overhead exceeds its benefit.
- **Probe Purchase Justified Economically:** `False`

## Controller Comparisons

| Controller | Runs | Energy (J/token) | Latency (s/token) | Greedy Mismatches |
|---|---:|---:|---:|---:|
| `fixed` | 30 | 2.626347 | 0.159634 | 13 |
| `frozen_context` | 30 | 2.914433 | 0.176679 | 12 |
| `bandit` | 30 | 2.730298 | 0.165373 | 8 |
| `adaptive` | 30 | 2.727531 | 0.165563 | 12 |
| `ordinary` | 30 | 3.062580 | 0.185448 | 0 |
| `never_observe` | 30 | 2.967875 | 0.180407 | 12 |
| `selected_observe` | 30 | 3.365953 | 0.202788 | 12 |
| `always_observe` | 30 | 3.561523 | 0.214850 | 12 |

## Economic Probe Decision Rule

- **Selected-observer probe cost (median paired delta):** 26.068746499200003 J/request
- **All-observer probe cost (median paired delta):** 38.65200950159999 J/request
- **Controller decision cost:** 0.0196 J/request (ledger overhead seconds x mean adaptive board power (estimate))
- **Adaptive minus fixed:** +7.9599 J/request
- **Measured Probe Hurdle Cost:** 26.0894 J
- **Expected Future Benefit:** -79.5985 J
- **Net Expected Gain:** -105.6879 J
- **Economic Decision:** `REJECT PROBES`

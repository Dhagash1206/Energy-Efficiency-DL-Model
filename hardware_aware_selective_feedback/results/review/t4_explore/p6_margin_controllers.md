# Phase P6: Controller Ablation Study & Economic Probe Analysis

- **Adaptive Beats Fixed Baseline:** `False`
- **Deployment Recommendation:** Retain the development-selected fixed baseline as deployment choice; adaptive selector overhead exceeds its benefit.
- **Probe Purchase Justified Economically:** `False`

## Controller Comparisons

| Controller | Runs | Energy (J/token) | Latency (s/token) | Greedy Mismatches |
|---|---:|---:|---:|---:|
| `fixed` | 120 | 1.258716 | 0.019146 | 8 |
| `frozen_context` | 120 | 1.337596 | 0.020340 | 6 |
| `bandit` | 120 | 1.307394 | 0.019817 | 6 |
| `adaptive` | 120 | 1.434665 | 0.021734 | 0 |
| `ordinary` | 120 | 1.434028 | 0.021787 | 0 |
| `never_observe` | 120 | 1.337117 | 0.020336 | 6 |
| `selected_observe` | 120 | 1.403167 | 0.021522 | 6 |
| `always_observe` | 120 | 1.440561 | 0.021996 | 6 |

## Economic Probe Decision Rule

- **Selected-observer probe cost (median paired delta):** 5.730000000000004 J/request
- **All-observer probe cost (median paired delta):** 6.521000000000004 J/request
- **Controller decision cost:** 0.8340 J/request (ledger overhead seconds x mean adaptive board power (estimate))
- **Adaptive minus fixed:** +13.1287 J/request
- **Measured Probe Hurdle Cost:** 6.5650 J
- **Expected Future Benefit:** -131.2874 J
- **Net Expected Gain:** -137.8523 J
- **Economic Decision:** `REJECT PROBES`

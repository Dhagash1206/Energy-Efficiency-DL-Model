# Phase P6: Controller Ablation Study & Economic Probe Analysis

- **Adaptive Beats Fixed Baseline:** `False`
- **Deployment Recommendation:** Retain the development-selected fixed baseline as deployment choice; adaptive selector overhead exceeds its benefit.
- **Probe Purchase Justified Economically:** `False`

## Controller Comparisons

| Controller | Runs | Energy (J/token) | Latency (s/token) | Greedy Mismatches |
|---|---:|---:|---:|---:|
| `fixed` | 120 | 1.305389 | 0.019277 | 8 |
| `frozen_context` | 120 | 1.384896 | 0.020505 | 6 |
| `bandit` | 120 | 1.356345 | 0.019983 | 6 |
| `adaptive` | 120 | 1.335289 | 0.019682 | 6 |
| `ordinary` | 120 | 1.495978 | 0.021982 | 0 |
| `never_observe` | 120 | 1.389713 | 0.020536 | 6 |
| `selected_observe` | 120 | 1.439175 | 0.021401 | 6 |
| `always_observe` | 120 | 1.466399 | 0.021785 | 6 |

## Economic Probe Decision Rule

- **Selected-observer probe cost (median paired delta):** 3.361749999999997 J/request
- **All-observer probe cost (median paired delta):** 6.217500000000001 J/request
- **Controller decision cost:** 0.8245 J/request (ledger overhead seconds x mean adaptive board power (estimate))
- **Adaptive minus fixed:** +2.2311 J/request
- **Measured Probe Hurdle Cost:** 4.1872 J
- **Expected Future Benefit:** -22.3106 J
- **Net Expected Gain:** -26.4979 J
- **Economic Decision:** `REJECT PROBES`

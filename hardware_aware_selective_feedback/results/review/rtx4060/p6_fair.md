# Phase P6: Controller Ablation Study & Economic Probe Analysis

- **Adaptive Beats Fixed Baseline:** `False`
- **Deployment Recommendation:** Retain the development-selected fixed baseline as deployment choice; adaptive selector overhead exceeds its benefit.
- **Probe Purchase Justified Economically:** `False`

## Controller Comparisons

| Controller | Runs | Energy (J/token) | Latency (s/token) | Greedy Mismatches |
|---|---:|---:|---:|---:|
| `fixed` | 120 | 1.029323 | 0.017598 | 8 |
| `frozen_context` | 120 | 1.207199 | 0.020725 | 6 |
| `bandit` | 120 | 1.118229 | 0.019372 | 8 |
| `adaptive` | 120 | 1.099379 | 0.019153 | 6 |
| `ordinary` | 120 | 1.254048 | 0.021939 | 4 |
| `never_observe` | 120 | 1.200053 | 0.020731 | 6 |
| `selected_observe` | 120 | 1.361793 | 0.022876 | 6 |
| `always_observe` | 120 | 1.409085 | 0.023581 | 6 |

## Economic Probe Decision Rule

- **Selected-observer probe cost (median paired delta):** 11.387499999999996 J/request
- **All-observer probe cost (median paired delta):** 13.453249999999993 J/request
- **Controller decision cost:** 0.3852 J/request (ledger overhead seconds x mean adaptive board power (estimate))
- **Adaptive minus fixed:** +5.2238 J/request
- **Measured Probe Hurdle Cost:** 11.7737 J
- **Expected Future Benefit:** -52.2381 J
- **Net Expected Gain:** -64.0118 J
- **Economic Decision:** `REJECT PROBES`

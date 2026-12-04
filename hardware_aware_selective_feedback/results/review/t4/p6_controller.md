# Phase P6: Controller Ablation Study & Economic Probe Analysis

- **Adaptive Beats Fixed Baseline:** `False`
- **Deployment Recommendation:** Retain the development-selected fixed baseline as deployment choice; adaptive selector overhead exceeds its benefit.
- **Probe Purchase Justified Economically:** `False`

## Controller Comparisons

| Controller | Runs | Energy (J/token) | Latency (s/token) | Greedy Mismatches |
|---|---:|---:|---:|---:|
| `fixed` | 120 | 1.322114 | 0.019512 | 8 |
| `frozen_context` | 120 | 1.407428 | 0.020775 | 6 |
| `bandit` | 120 | 1.507452 | 0.022152 | 1 |
| `adaptive` | 120 | 1.514077 | 0.022243 | 0 |
| `ordinary` | 120 | 1.514874 | 0.022241 | 0 |
| `never_observe` | 120 | 1.410487 | 0.020746 | 6 |
| `selected_observe` | 120 | 1.451194 | 0.021533 | 6 |
| `always_observe` | 120 | 1.474678 | 0.021853 | 6 |

## Economic Probe Decision Rule

- **Selected-observer probe cost (median paired delta):** 3.020249999999997 J/request
- **All-observer probe cost (median paired delta):** 5.828499999999998 J/request
- **Controller decision cost:** 0.8261 J/request (ledger overhead seconds x mean adaptive board power (estimate))
- **Adaptive minus fixed:** +14.2469 J/request
- **Measured Probe Hurdle Cost:** 3.8473 J
- **Expected Future Benefit:** -142.4688 J
- **Net Expected Gain:** -146.3162 J
- **Economic Decision:** `REJECT PROBES`

# Phase P6: Controller Ablation Study & Economic Probe Analysis

- **Adaptive Beats Fixed Baseline:** `False`
- **Deployment Recommendation:** Retain the development-selected fixed baseline as deployment choice; adaptive selector overhead exceeds its benefit.
- **Probe Purchase Justified Economically:** `False`

## Controller Comparisons

| Controller | Runs | Energy (J/token) | Latency (s/token) | Greedy Mismatches |
|---|---:|---:|---:|---:|
| `fixed` | 30 | 2.623204 | 0.159306 | 13 |
| `frozen_context` | 30 | 3.056837 | 0.185526 | 12 |
| `bandit` | 30 | 2.979731 | 0.180693 | 0 |
| `adaptive` | 30 | 2.918710 | 0.176763 | 0 |
| `ordinary` | 30 | 3.023973 | 0.183124 | 0 |
| `never_observe` | 30 | 2.969787 | 0.180694 | 12 |
| `selected_observe` | 30 | 3.423976 | 0.206942 | 12 |
| `always_observe` | 30 | 3.593198 | 0.216950 | 12 |

## Economic Probe Decision Rule

- **Selected-observer probe cost (median paired delta):** 34.18610800139997 J/request
- **All-observer probe cost (median paired delta):** 38.423899997999996 J/request
- **Controller decision cost:** 0.0199 J/request (ledger overhead seconds x mean adaptive board power (estimate))
- **Adaptive minus fixed:** +23.2465 J/request
- **Measured Probe Hurdle Cost:** 34.2070 J
- **Expected Future Benefit:** -232.4649 J
- **Net Expected Gain:** -266.6719 J
- **Economic Decision:** `REJECT PROBES`

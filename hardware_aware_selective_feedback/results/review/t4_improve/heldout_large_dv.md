# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-05T15:48:36.572174+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `ordinary` (depth=0, draft_length=0)
- **Winner Metric:** `1.3445911327015996`
- **Candidates Evaluated:** 3
- **Total Tuning Energy:** 129845.9395 J
- **Total Tuning Time:** 1905.91 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k2` | 4 | 2 | 400 | 22 | 0.016626 | 1.136552 | 0.0055 | DISQUALIFIED |
| `fixed_d4_k3` | 4 | 3 | 400 | 6 | 0.016983 | 1.159597 | 0.0018 | DISQUALIFIED |
| `ordinary` | 0 | 0 | 400 | 0 | 0.019832 | 1.344591 | 0.0075 | Yes |

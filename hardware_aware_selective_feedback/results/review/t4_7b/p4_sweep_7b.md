# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-04T19:09:36.886960+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `fixed_d4_k3` (depth=4, draft_length=3)
- **Winner Metric:** `2.686202183984116`
- **Candidates Evaluated:** 8
- **Total Tuning Energy:** 59345.2720 J
- **Total Tuning Time:** 969.07 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k3` | 4 | 3 | 16 | 0 | 0.041217 | 2.686202 | n/a | Yes |
| `fixed_d8_k3` | 8 | 3 | 16 | 0 | 0.046331 | 3.011330 | n/a | Yes |
| `fixed_d8_k2` | 8 | 2 | 16 | 0 | 0.047303 | 3.090309 | n/a | Yes |
| `fixed_d8_k4` | 8 | 4 | 16 | 0 | 0.048800 | 3.148755 | n/a | Yes |
| `fixed_d12_k3` | 12 | 3 | 16 | 1 | 0.055901 | 3.585835 | n/a | DISQUALIFIED |
| `fixed_d16_k3` | 16 | 3 | 16 | 0 | 0.079079 | 4.887069 | n/a | Yes |
| `fixed_d24_k3` | 24 | 3 | 16 | 0 | 0.124597 | 7.453614 | n/a | Yes |
| `ordinary` | 0 | 0 | 16 | 0 | 0.198118 | 11.412381 | n/a | Yes |

# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-04T20:06:22.661639+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `ordinary` (depth=0, draft_length=0)
- **Winner Metric:** `10.776784138342279`
- **Candidates Evaluated:** 3
- **Total Tuning Energy:** 120481.2560 J
- **Total Tuning Time:** 1970.96 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k3` | 4 | 3 | 60 | 3 | 0.054109 | 3.542129 | n/a | DISQUALIFIED |
| `fixed_d8_k3` | 8 | 3 | 60 | 5 | 0.058312 | 3.799904 | n/a | DISQUALIFIED |
| `ordinary` | 0 | 0 | 60 | 0 | 0.183819 | 10.776784 | n/a | Yes |

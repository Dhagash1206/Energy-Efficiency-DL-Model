# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-04T08:56:34.573729+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `fixed_d4_k1` (depth=4, draft_length=1)
- **Winner Metric:** `1.1548576609745382`
- **Candidates Evaluated:** 7
- **Total Tuning Energy:** 43617.1469 J
- **Total Tuning Time:** 803.76 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k1` | 4 | 1 | 32 | 0 | 0.021689 | 1.154858 | 0.0016 | Yes |
| `fixed_d4_k3` | 4 | 3 | 32 | 2 | 0.018061 | 1.174661 | 0.0037 | DISQUALIFIED |
| `fixed_d4_k2` | 4 | 2 | 32 | 2 | 0.019307 | 1.202339 | 0.0130 | DISQUALIFIED |
| `fixed_d8_k2` | 8 | 2 | 32 | 0 | 0.022622 | 1.235552 | 0.0020 | Yes |
| `fixed_d8_k1` | 8 | 1 | 32 | 2 | 0.024203 | 1.252864 | 0.0337 | DISQUALIFIED |
| `fixed_d12_k3` | 12 | 3 | 32 | 2 | 0.025782 | 1.307178 | 0.0039 | DISQUALIFIED |
| `ordinary` | 0 | 0 | 32 | 0 | 0.029495 | 1.417967 | 0.0034 | Yes |

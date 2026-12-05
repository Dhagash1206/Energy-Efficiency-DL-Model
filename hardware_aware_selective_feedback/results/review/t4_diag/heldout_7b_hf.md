# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-05T03:04:51.298941+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `ordinary` (depth=0, draft_length=0)
- **Winner Metric:** `4.996366353607633`
- **Candidates Evaluated:** 3
- **Total Tuning Energy:** 77442.0690 J
- **Total Tuning Time:** 1151.29 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k3` | 4 | 3 | 60 | 3 | 0.049298 | 3.293475 | n/a | DISQUALIFIED |
| `fixed_d8_k3` | 8 | 3 | 60 | 5 | 0.050685 | 3.398986 | n/a | DISQUALIFIED |
| `ordinary` | 0 | 0 | 60 | 0 | 0.073799 | 4.996366 | n/a | Yes |

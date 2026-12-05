# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-05T16:14:16.560363+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `ordinary` (depth=0, draft_length=0)
- **Winner Metric:** `4.271474062390465`
- **Candidates Evaluated:** 10
- **Total Tuning Energy:** 58174.8957 J
- **Total Tuning Time:** 867.03 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k3` | 4 | 3 | 16 | 1 | 0.038421 | 2.572808 | n/a | DISQUALIFIED |
| `fixed_d4_k4` | 4 | 4 | 16 | 1 | 0.038794 | 2.604399 | n/a | DISQUALIFIED |
| `fixed_d4_k2` | 4 | 2 | 16 | 1 | 0.039970 | 2.680966 | n/a | DISQUALIFIED |
| `fixed_d8_k3` | 8 | 3 | 16 | 1 | 0.040600 | 2.700890 | n/a | DISQUALIFIED |
| `fixed_d8_k4` | 8 | 4 | 16 | 1 | 0.041108 | 2.752911 | n/a | DISQUALIFIED |
| `fixed_d8_k2` | 8 | 2 | 16 | 2 | 0.042003 | 2.803372 | n/a | DISQUALIFIED |
| `fixed_d12_k3` | 12 | 3 | 16 | 2 | 0.045818 | 3.069628 | n/a | DISQUALIFIED |
| `fixed_d16_k3` | 16 | 3 | 16 | 2 | 0.048832 | 3.282173 | n/a | DISQUALIFIED |
| `fixed_d24_k3` | 24 | 3 | 16 | 1 | 0.056705 | 3.818669 | n/a | DISQUALIFIED |
| `ordinary` | 0 | 0 | 16 | 0 | 0.063172 | 4.271474 | n/a | Yes |

# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-04T18:27:24.078610+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `fixed_d4_k3` (depth=4, draft_length=3)
- **Winner Metric:** `3.8516404368241934`
- **Candidates Evaluated:** 7
- **Total Tuning Energy:** 21062.9042 J
- **Total Tuning Time:** 1296.39 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k3` | 4 | 3 | 12 | 0 | 0.237151 | 3.851640 | n/a | Yes |
| `ordinary` | 0 | 0 | 12 | 0 | 0.238948 | 3.868823 | n/a | Yes |
| `fixed_d4_k2` | 4 | 2 | 12 | 0 | 0.238145 | 3.882173 | n/a | Yes |
| `fixed_d8_k2` | 8 | 2 | 12 | 0 | 0.252707 | 4.121677 | n/a | Yes |
| `fixed_d4_k1` | 4 | 1 | 12 | 0 | 0.256552 | 4.144413 | n/a | Yes |
| `fixed_d8_k1` | 8 | 1 | 12 | 0 | 0.256575 | 4.181878 | n/a | Yes |
| `fixed_d12_k3` | 12 | 3 | 12 | 0 | 0.262382 | 4.259751 | n/a | Yes |

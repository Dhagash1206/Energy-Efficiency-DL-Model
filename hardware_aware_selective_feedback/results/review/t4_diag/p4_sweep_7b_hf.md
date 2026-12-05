# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-05T02:36:46.986008+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `fixed_d4_k3` (depth=4, draft_length=3)
- **Winner Metric:** `2.4969311714096625`
- **Candidates Evaluated:** 8
- **Total Tuning Energy:** 38540.0020 J
- **Total Tuning Time:** 573.28 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k3` | 4 | 3 | 16 | 0 | 0.037502 | 2.496931 | n/a | Yes |
| `fixed_d8_k4` | 8 | 4 | 16 | 0 | 0.039647 | 2.661124 | n/a | Yes |
| `fixed_d8_k3` | 8 | 3 | 16 | 0 | 0.039924 | 2.671473 | n/a | Yes |
| `fixed_d8_k2` | 8 | 2 | 16 | 0 | 0.042462 | 2.830363 | n/a | Yes |
| `fixed_d12_k3` | 12 | 3 | 16 | 1 | 0.043712 | 2.943351 | n/a | DISQUALIFIED |
| `fixed_d16_k3` | 16 | 3 | 16 | 0 | 0.048424 | 3.258680 | n/a | Yes |
| `fixed_d24_k3` | 24 | 3 | 16 | 0 | 0.058768 | 3.974481 | n/a | Yes |
| `ordinary` | 0 | 0 | 16 | 0 | 0.068966 | 4.669885 | n/a | Yes |

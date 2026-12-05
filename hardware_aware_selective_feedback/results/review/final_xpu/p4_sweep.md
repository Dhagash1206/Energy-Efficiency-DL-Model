# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-04T21:18:32.811380+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `ordinary` (depth=0, draft_length=0)
- **Winner Metric:** `3.0049671301429566`
- **Candidates Evaluated:** 13
- **Total Tuning Energy:** 117560.3951 J
- **Total Tuning Time:** 7124.80 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k2` | 4 | 2 | 32 | 8 | 0.136260 | 2.248163 | 0.0687 | DISQUALIFIED |
| `fixed_d4_k3` | 4 | 3 | 32 | 16 | 0.137046 | 2.260378 | 0.0300 | DISQUALIFIED |
| `fixed_d4_k1` | 4 | 1 | 32 | 10 | 0.148415 | 2.451708 | 0.0066 | DISQUALIFIED |
| `fixed_d4_k4` | 4 | 4 | 32 | 10 | 0.155298 | 2.563125 | 0.0119 | DISQUALIFIED |
| `fixed_d8_k1` | 8 | 1 | 32 | 8 | 0.160120 | 2.640419 | 0.0224 | DISQUALIFIED |
| `fixed_d8_k2` | 8 | 2 | 32 | 12 | 0.160553 | 2.647951 | 0.0011 | DISQUALIFIED |
| `fixed_d8_k4` | 8 | 4 | 32 | 8 | 0.162825 | 2.685984 | 0.0277 | DISQUALIFIED |
| `fixed_d8_k3` | 8 | 3 | 32 | 12 | 0.166722 | 2.750918 | 0.1032 | DISQUALIFIED |
| `fixed_d12_k1` | 12 | 1 | 32 | 6 | 0.177497 | 2.930745 | 0.0621 | DISQUALIFIED |
| `fixed_d12_k2` | 12 | 2 | 32 | 4 | 0.177708 | 2.935756 | 0.0365 | DISQUALIFIED |
| `fixed_d12_k3` | 12 | 3 | 32 | 6 | 0.182144 | 3.003145 | 0.0163 | DISQUALIFIED |
| `ordinary` | 0 | 0 | 32 | 0 | 0.182089 | 3.004967 | 0.0287 | Yes |
| `fixed_d12_k4` | 12 | 4 | 32 | 2 | 0.183746 | 3.029137 | 0.0251 | DISQUALIFIED |

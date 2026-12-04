# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-04T07:40:45.196005+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `ordinary` (depth=0, draft_length=0)
- **Winner Metric:** `1.3569644602664215`
- **Candidates Evaluated:** 13
- **Total Tuning Energy:** 45817.0448 J
- **Total Tuning Time:** 690.18 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k3` | 4 | 3 | 32 | 6 | 0.014968 | 0.991653 | 0.0006 | DISQUALIFIED |
| `fixed_d4_k2` | 4 | 2 | 32 | 4 | 0.015035 | 1.000800 | 0.0106 | DISQUALIFIED |
| `fixed_d4_k4` | 4 | 4 | 32 | 8 | 0.015417 | 1.011520 | 0.0049 | DISQUALIFIED |
| `fixed_d4_k1` | 4 | 1 | 32 | 4 | 0.016126 | 1.067970 | 0.0112 | DISQUALIFIED |
| `fixed_d8_k3` | 8 | 3 | 32 | 10 | 0.017256 | 1.138711 | 0.0096 | DISQUALIFIED |
| `fixed_d8_k2` | 8 | 2 | 32 | 4 | 0.017192 | 1.140407 | 0.0164 | DISQUALIFIED |
| `fixed_d8_k1` | 8 | 1 | 32 | 4 | 0.017462 | 1.166568 | 0.0057 | DISQUALIFIED |
| `fixed_d8_k4` | 8 | 4 | 32 | 12 | 0.017742 | 1.178782 | 0.0034 | DISQUALIFIED |
| `fixed_d12_k2` | 12 | 2 | 32 | 8 | 0.018455 | 1.224169 | 0.0067 | DISQUALIFIED |
| `fixed_d12_k3` | 12 | 3 | 32 | 18 | 0.018667 | 1.239656 | 0.0060 | DISQUALIFIED |
| `fixed_d12_k1` | 12 | 1 | 32 | 10 | 0.018955 | 1.263827 | 0.0190 | DISQUALIFIED |
| `fixed_d12_k4` | 12 | 4 | 32 | 16 | 0.018962 | 1.264600 | 0.0128 | DISQUALIFIED |
| `ordinary` | 0 | 0 | 32 | 0 | 0.020412 | 1.356964 | 0.0127 | Yes |

# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-04T08:40:36.415945+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `ordinary` (depth=0, draft_length=0)
- **Winner Metric:** `2.53165407938258`
- **Candidates Evaluated:** 7
- **Total Tuning Energy:** 50831.4388 J
- **Total Tuning Time:** 1273.96 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k3` | 4 | 3 | 32 | 24 | 0.042075 | 1.716312 | 0.0043 | DISQUALIFIED |
| `fixed_d4_k2` | 4 | 2 | 32 | 18 | 0.043895 | 1.775541 | 0.0108 | DISQUALIFIED |
| `fixed_d4_k1` | 4 | 1 | 32 | 12 | 0.049276 | 1.958871 | 0.0001 | DISQUALIFIED |
| `fixed_d8_k2` | 8 | 2 | 32 | 16 | 0.051940 | 2.074276 | 0.0098 | DISQUALIFIED |
| `fixed_d8_k1` | 8 | 1 | 32 | 8 | 0.053815 | 2.131204 | 0.0026 | DISQUALIFIED |
| `fixed_d12_k3` | 12 | 3 | 32 | 20 | 0.058369 | 2.324063 | 0.0067 | DISQUALIFIED |
| `ordinary` | 0 | 0 | 32 | 0 | 0.064215 | 2.531654 | 0.0010 | Yes |

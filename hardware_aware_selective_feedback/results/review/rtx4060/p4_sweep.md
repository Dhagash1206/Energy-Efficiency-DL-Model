# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-06T07:15:39.209400+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `fixed_d4_k3` (depth=4, draft_length=3)
- **Winner Metric:** `0.8627802967563837`
- **Candidates Evaluated:** 13
- **Total Tuning Energy:** 59679.9709 J
- **Total Tuning Time:** 1201.33 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k2` | 4 | 2 | 48 | 3 | 0.017804 | 0.840754 | 0.0386 | DISQUALIFIED |
| `fixed_d4_k3` | 4 | 3 | 48 | 0 | 0.016111 | 0.862780 | 0.0165 | Yes |
| `fixed_d4_k1` | 4 | 1 | 48 | 3 | 0.016378 | 0.875460 | 0.0123 | DISQUALIFIED |
| `fixed_d4_k4` | 4 | 4 | 48 | 0 | 0.018061 | 0.879681 | 0.0285 | Yes |
| `fixed_d8_k1` | 8 | 1 | 48 | 6 | 0.020737 | 0.954933 | 0.0566 | DISQUALIFIED |
| `fixed_d8_k2` | 8 | 2 | 48 | 6 | 0.020644 | 0.977783 | 0.0313 | DISQUALIFIED |
| `fixed_d8_k3` | 8 | 3 | 48 | 3 | 0.019599 | 0.982167 | 0.0207 | DISQUALIFIED |
| `fixed_d8_k4` | 8 | 4 | 48 | 3 | 0.019656 | 1.022986 | 0.0200 | DISQUALIFIED |
| `fixed_d12_k1` | 12 | 1 | 48 | 6 | 0.021487 | 1.051717 | 0.0338 | DISQUALIFIED |
| `fixed_d12_k2` | 12 | 2 | 48 | 6 | 0.020522 | 1.085081 | 0.0189 | DISQUALIFIED |
| `fixed_d12_k4` | 12 | 4 | 48 | 6 | 0.023006 | 1.091619 | 0.0443 | DISQUALIFIED |
| `fixed_d12_k3` | 12 | 3 | 48 | 6 | 0.021919 | 1.111617 | 0.0244 | DISQUALIFIED |
| `ordinary` | 0 | 0 | 48 | 6 | 0.023784 | 1.166852 | 0.0354 | DISQUALIFIED |

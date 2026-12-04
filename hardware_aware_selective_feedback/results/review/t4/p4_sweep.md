# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-04T12:34:00.954031+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `fixed_d4_k2` (depth=4, draft_length=2)
- **Winner Metric:** `1.0555912654777304`
- **Candidates Evaluated:** 13
- **Total Tuning Energy:** 48419.0826 J
- **Total Tuning Time:** 711.52 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k3` | 4 | 3 | 32 | 2 | 0.015547 | 1.050892 | 0.0150 | DISQUALIFIED |
| `fixed_d4_k2` | 4 | 2 | 32 | 0 | 0.015564 | 1.055591 | 0.0005 | Yes |
| `fixed_d4_k4` | 4 | 4 | 32 | 2 | 0.015927 | 1.081406 | 0.0013 | DISQUALIFIED |
| `fixed_d4_k1` | 4 | 1 | 32 | 0 | 0.016660 | 1.138249 | 0.0049 | Yes |
| `fixed_d8_k2` | 8 | 2 | 32 | 2 | 0.017863 | 1.206977 | 0.0026 | DISQUALIFIED |
| `fixed_d8_k3` | 8 | 3 | 32 | 4 | 0.017951 | 1.219756 | 0.0038 | DISQUALIFIED |
| `fixed_d8_k1` | 8 | 1 | 32 | 2 | 0.018076 | 1.234838 | 0.0125 | DISQUALIFIED |
| `fixed_d8_k4` | 8 | 4 | 32 | 4 | 0.018482 | 1.252607 | 0.0050 | DISQUALIFIED |
| `fixed_d12_k2` | 12 | 2 | 32 | 2 | 0.019130 | 1.300631 | 0.0046 | DISQUALIFIED |
| `fixed_d12_k3` | 12 | 3 | 32 | 2 | 0.019475 | 1.329824 | 0.0032 | DISQUALIFIED |
| `fixed_d12_k4` | 12 | 4 | 32 | 2 | 0.019680 | 1.338238 | 0.0036 | DISQUALIFIED |
| `fixed_d12_k1` | 12 | 1 | 32 | 2 | 0.019624 | 1.343076 | 0.0037 | DISQUALIFIED |
| `ordinary` | 0 | 0 | 32 | 0 | 0.021210 | 1.452119 | 0.0030 | Yes |

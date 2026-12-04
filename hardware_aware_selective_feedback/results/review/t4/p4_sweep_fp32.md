# Phase P4: Development Fixed Baseline Sweep & Selection

- **Frozen At (UTC):** `2026-12-04T13:52:47.617170+00:00`
- **Selection Objective:** `energy_j_per_token`
- **Winning Action:** `fixed_d4_k3` (depth=4, draft_length=3)
- **Winner Metric:** `1.428358316566063`
- **Candidates Evaluated:** 11
- **Total Tuning Energy:** 52964.0622 J
- **Total Tuning Time:** 787.13 s

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Valid Winner |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k3` | 4 | 3 | 32 | 0 | 0.021333 | 1.428358 | 0.0018 | Yes |
| `fixed_d4_k4` | 4 | 4 | 32 | 0 | 0.023154 | 1.541400 | 0.0061 | Yes |
| `fixed_d8_k3` | 8 | 3 | 32 | 0 | 0.023114 | 1.547601 | 0.0060 | Yes |
| `fixed_d8_k1` | 8 | 1 | 32 | 0 | 0.023345 | 1.579261 | 0.0001 | Yes |
| `fixed_d8_k2` | 8 | 2 | 32 | 0 | 0.023635 | 1.592926 | 0.0084 | Yes |
| `fixed_d12_k2` | 12 | 2 | 32 | 0 | 0.024191 | 1.636910 | 0.0029 | Yes |
| `fixed_d12_k3` | 12 | 3 | 32 | 0 | 0.024451 | 1.642509 | 0.0062 | Yes |
| `fixed_d12_k1` | 12 | 1 | 32 | 0 | 0.024490 | 1.653434 | 0.0101 | Yes |
| `fixed_d8_k4` | 8 | 4 | 32 | 0 | 0.024948 | 1.674634 | 0.0040 | Yes |
| `fixed_d12_k4` | 12 | 4 | 32 | 0 | 0.025495 | 1.718677 | 0.0003 | Yes |
| `ordinary` | 0 | 0 | 32 | 0 | 0.025805 | 1.745545 | 0.0006 | Yes |

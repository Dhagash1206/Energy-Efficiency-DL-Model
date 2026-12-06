# Held-out fixed baseline comparison

Baseline selection uses the calibration prompts. This report records held-out measurements.

## Evaluated Candidates

| Candidate | Depth | Draft Length | Runs | Mismatches | Latency (s/tok) | Energy (J/tok) | SD across repeats | Exact Output |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `fixed_d4_k2` | 4 | 2 | 60 | 2 | 0.016839 | 0.946881 | n/a | No |
| `ordinary` | 0 | 0 | 60 | 0 | 0.021053 | 1.144657 | n/a | Yes |

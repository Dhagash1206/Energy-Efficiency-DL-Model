# Predicted adaptation headroom (energy model + acceptance variability)

Predicted per-prompt oracle headroom over the best fixed configuration (`d4_k1`): **2.14%** (95% CI 0.08% to 4.04%, 12 prompts).

Acceptance SD across prompts by draft depth: d4: 0.127, d8: 0.091, d12: 0.054

## Headroom vs acceptance variability (s = 1 is the measured spread)

| Variance scale s | Predicted headroom | Best fixed |
|---:|---:|---|
| 0.0 | 0.00% | `d4_k1` |
| 0.5 | 0.50% | `d4_k1` |
| 1.0 | 2.14% | `d4_k1` |
| 1.5 | 5.68% | `d4_k1` |
| 2.0 | 9.53% | `d4_k1` |
| 3.0 | 13.30% | `d4_k1` |

## Headroom map (rows: variance scale, columns: draft-cost scale)

| s \ draft cost x | 0.25 | 0.5 | 1 | 2 | 4 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 0.5 | 0.46% | 0.08% | 0.50% | 0.24% | 0.00% |
| 1 | 1.42% | 2.55% | 2.14% | 1.27% | 0.00% |
| 2 | 6.68% | 9.34% | 9.53% | 4.69% | 0.00% |
| 3 | 11.43% | 14.04% | 13.30% | 7.26% | 0.00% |

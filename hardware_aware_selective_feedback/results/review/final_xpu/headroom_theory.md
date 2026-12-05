# Predicted adaptation headroom (energy model + acceptance variability)

Predicted per-prompt oracle headroom over the best fixed configuration (`d4_k1`): **4.71%** (95% CI 1.54% to 6.91%, 13 prompts).
Measured (per_prompt_crossfit): **24.49%** (95% CI 13.34% to 30.59%).

Acceptance SD across prompts by draft depth: d4: 0.152, d8: 0.148, d12: 0.072

## Headroom vs acceptance variability (s = 1 is the measured spread)

| Variance scale s | Predicted headroom | Best fixed |
|---:|---:|---|
| 0.0 | 0.00% | `d4_k2` |
| 0.5 | 1.59% | `d4_k1` |
| 1.0 | 4.71% | `d4_k1` |
| 1.5 | 7.72% | `d4_k1` |
| 2.0 | 11.59% | `d4_k1` |
| 3.0 | 18.62% | `d4_k1` |

## Headroom map (rows: variance scale, columns: draft-cost scale)

| s \ draft cost x | 0.25 | 0.5 | 1 | 2 | 4 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 0.5 | 0.91% | 2.66% | 1.59% | 0.62% | 0.00% |
| 1 | 4.81% | 8.80% | 4.71% | 3.38% | 0.00% |
| 2 | 10.96% | 17.27% | 11.59% | 10.61% | 0.00% |
| 3 | 16.11% | 20.95% | 18.62% | 12.10% | 0.00% |

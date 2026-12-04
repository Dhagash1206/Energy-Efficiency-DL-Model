# Predicted adaptation headroom (energy model + acceptance variability)

Predicted per-prompt oracle headroom over the best fixed configuration (`d4_k1`): **7.56%** (95% CI 2.72% to 10.56%, 15 prompts).
Measured (per_prompt_crossfit): **10.96%** (95% CI 7.47% to 15.33%).

Acceptance SD across prompts by draft depth: d4: 0.181, d8: 0.156, d12: 0.052

## Headroom vs acceptance variability (s = 1 is the measured spread)

| Variance scale s | Predicted headroom | Best fixed |
|---:|---:|---|
| 0.0 | 0.00% | `d4_k2` |
| 0.5 | 2.21% | `d4_k2` |
| 1.0 | 7.56% | `d4_k1` |
| 1.5 | 12.25% | `d4_k1` |
| 2.0 | 16.73% | `d4_k1` |
| 3.0 | 19.06% | `d4_k1` |

## Headroom map (rows: variance scale, columns: draft-cost scale)

| s \ draft cost x | 0.25 | 0.5 | 1 | 2 | 4 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 0.5 | 0.16% | 1.41% | 2.21% | 0.61% | 0.00% |
| 1 | 2.35% | 6.64% | 7.56% | 3.79% | 0.11% |
| 2 | 7.22% | 14.03% | 16.73% | 12.64% | 0.86% |
| 3 | 12.71% | 18.81% | 19.06% | 16.02% | 1.42% |

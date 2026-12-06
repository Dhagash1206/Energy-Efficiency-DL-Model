# Predicted adaptation headroom (energy model + acceptance variability)

Predicted per-prompt oracle headroom over the best fixed configuration (`d4_k1`): **6.16%** (95% CI 2.58% to 9.34%, 14 prompts).
Measured (per_prompt_crossfit): **4.32%** (95% CI 0.87% to 7.42%).

Acceptance SD across prompts by draft depth: d4: 0.175, d8: 0.155, d12: 0.055

## Headroom vs acceptance variability (s = 1 is the measured spread)

| Variance scale s | Predicted headroom | Best fixed |
|---:|---:|---|
| 0.0 | 0.00% | `d4_k1` |
| 0.5 | 1.27% | `d4_k1` |
| 1.0 | 6.16% | `d4_k1` |
| 1.5 | 10.29% | `d4_k1` |
| 2.0 | 14.76% | `d4_k1` |
| 3.0 | 17.37% | `d4_k1` |

## Headroom map (rows: variance scale, columns: draft-cost scale)

| s \ draft cost x | 0.25 | 0.5 | 1 | 2 | 4 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 0.5 | 0.19% | 1.85% | 1.27% | 1.19% | 0.00% |
| 1 | 2.73% | 7.12% | 6.16% | 4.49% | 0.00% |
| 2 | 7.90% | 14.53% | 14.76% | 11.07% | 0.00% |
| 3 | 13.64% | 19.35% | 17.37% | 13.78% | 0.00% |

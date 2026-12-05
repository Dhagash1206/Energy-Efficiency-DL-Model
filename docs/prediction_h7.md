# H7 prospective predictions (committed before any of these results exist)

Written Friday 5 Dec 2026, before the teammates' RTX 3050 / RTX 4050 results arrived and before
Kaggle run B (CodeLlama-7B, Llama3-8B). Method: `cost_model_check.py` / `transfer_check.py`
cost model with **zero fitted parameters**; acceptance (drafted tokens and committed tokens per
cycle) is taken from sweeps on *other* devices or models; draft cost from parameter counts.
Energy ratio = configuration J/token ÷ ordinary J/token in the same development sweep
(engine ordinary baseline for the RTX runs, lean baseline for run B).

Pass criteria (research_plan.md H7): regret of the predicted best ≤ 2 %; MAE ≤ 0.05 and
Spearman ≥ 0.8 for the full configuration table (memory-bound GPUs).

## 1. RTX 3050 Laptop and RTX 4050 Laptop, LayerSkip Llama-3.2-1B (strict H7 test)

Acceptance: mean of the T4 and Arc iGPU development sweeps (same model, same prompts).

| Config | Predicted ratio |
|---|---:|
| d4_k2 | 0.751 |
| d4_k3 | 0.753 |
| d4_k1 | 0.781 |
| d4_k4 | 0.826 |
| d8_k1 | 0.852 |
| (all 12) | see `results/review/h1/prediction_h7.json` |

- **Predicted best: d4_k2** (d4_k3 within 0.3 %; either is a pass if regret ≤ 2 %).
- **Predict-then-verify call:** deploy (both GPUs are memory-bound at batch 1).
- Expected failure mode, stated in advance: if a laptop GPU is launch-bound for a 1B model
  (small kernels), measured ratios sit above these values with the ranking preserved; the
  pass criterion for that case is the regret, not the MAE.

## 2. CodeLlama-7B LayerSkip on the T4 (run B; proxy acceptance)

Acceptance proxy: Llama2-7B LayerSkip on the T4 (same architecture and depth scale).
Predicted best **d4_k3, ratio 0.535**; next d8_k4 0.581, d8_k3 0.583. Code may be more predictable
than the Llama2 mix, so the measured acceptance is expected to be at least as high (ratio ≤ prediction).

## 3. Llama3-8B LayerSkip on the T4, int8 (run B diagnostic only; proxy acceptance)

Acceptance proxy: Llama2-7B (32 layers). The head is 6.4 % of a pass (vs 2 % for Llama2-7B),
so every ratio is higher. Predicted best **d4_k3, ratio 0.584**; d8_k3 0.620.
int8 kernels (bitsandbytes) are not memory-bound in the same way, so this point tests the
boundary of the model rather than its accuracy; the reduced draft vocabulary is predicted to
help the 8B by less than the 1B (head share 6.4 % vs 21 %).

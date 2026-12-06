# Final run: inputs for the paper

**Gate: NOT READY - required inputs missing**

| Source | Required missing | Optional missing (become limitations) |
|---|---|---|
| Tesla T4 | none | none |
| Tesla T4 (Llama2-7B) | none | none |
| Tesla T4 (Llama2-7B, lean baseline) | none | none |
| Tesla T4 final Kaggle run | none | none |
| Intel Arc iGPU | none | none |
| Intel Core Ultra CPU | none | none |
| RTX 3050 Laptop | decision_commit.txt, p4_sweep.json, phase0.json, heldout_lean_analysis.json | p5_live.json, p5_fair.json, cap512_analysis.json, headroom_run.json, boundary.json, diag_dv.json |
| RTX 4060 Laptop | none | boundary.json |

## H7 prospective predictions (committed before the results; checked first)

| Prediction | Target | Predicted best | Measured best | Regret | MAE | Spearman | Verdict |
|---|---|---|---|---:|---:|---:|---|
| rtx_1b_from_t4_igpu_acceptance | RTX 3050 Laptop | | | | | | not measured yet |
| rtx_1b_from_t4_igpu_acceptance | RTX 4060 Laptop | d4_k2 | d4_k2 | 0.0% | 0.027 | 0.99 | PASS |
| codellama7b_from_llama2_7b_acceptance | Tesla T4 final Kaggle run | d4_k3 | d4_k3 | 0.0% | 0.048 | 0.96 | PASS |

## Pooled analyses (results/review/final/)

- cost_model_check: ok
- transfer_check: ok
- controller_bound_t4: ok
- controller_bound_rtx4060: ok
- cross_device: ok

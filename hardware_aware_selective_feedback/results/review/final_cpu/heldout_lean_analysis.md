# Intel Core Ultra CPU held-out, lean ordinary baseline (exploratory)

Exploratory. Token cap 128; energy = `dynamic_energy_j`. Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); 95 % CI from a prompt bootstrap.

| Config | Dataset | View | Ratio | 95 % CI | Verdict |
|---|---|---|---:|---|---|
| d4_k3 | all | all_runs | 0.978 | 0.922–1.039 | inconclusive |
| d4_k3 | all | no_cap | 1.037 | 0.976–1.095 | inconclusive |
| d4_k3 | gsm8k | all_runs | 0.982 | 0.909–1.055 | inconclusive |
| d4_k3 | gsm8k | no_cap | 1.014 | 0.936–1.082 | inconclusive |
| d4_k3 | humaneval | all_runs | 0.973 | 0.890–1.085 | inconclusive |
| d4_k3 | humaneval | no_cap | 1.093 | 1.003–1.220 | candidate worse |

| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| d0_k0 | 30 | 6 | 0 | 2.3884 | 0.000 (15) | n/a | gsm8k 74, humaneval 74 |
| d4_k3 | 30 | 6 | 0 | 2.3370 | 0.000 (15) | n/a | gsm8k 74, humaneval 74 |

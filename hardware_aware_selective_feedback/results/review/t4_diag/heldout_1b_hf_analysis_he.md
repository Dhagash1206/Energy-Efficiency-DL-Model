# T4 1B held-out, lean ordinary baseline (exploratory)

Exploratory. Token cap 256; energy = `dynamic_energy_j`. Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); 95 % CI from a prompt bootstrap.

| Config | Dataset | View | Ratio | 95 % CI | Verdict |
|---|---|---|---:|---|---|
| d4_k2 | all | all_runs | 0.897 | 0.850–0.960 | candidate better |
| d4_k2 | all | no_cap | 1.020 | 0.981–1.061 | inconclusive |
| d4_k2 | gsm8k | all_runs | 0.944 | 0.881–1.024 | inconclusive |
| d4_k2 | gsm8k | no_cap | 1.020 | 0.974–1.066 | inconclusive |
| d4_k2 | humaneval | all_runs | 0.855 | 0.798–0.949 | candidate better |
| d4_k2 | humaneval | no_cap | 1.018 | 0.956–1.104 | inconclusive |
| d4_k3 | all | all_runs | 0.926 | 0.856–1.018 | inconclusive |
| d4_k3 | all | no_cap | 1.090 | 1.036–1.148 | candidate worse |
| d4_k3 | gsm8k | all_runs | 1.003 | 0.904–1.131 | inconclusive |
| d4_k3 | gsm8k | no_cap | 1.124 | 1.050–1.192 | candidate worse |
| d4_k3 | humaneval | all_runs | 0.846 | 0.768–0.978 | candidate better |
| d4_k3 | humaneval | no_cap | 1.038 | 0.972–1.136 | inconclusive |

| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| d0_k0 | 60 | 8 | 0 | 0.7240 | 0.067 (30) | 0.067 (30) | gsm8k 80, humaneval 83 |
| d4_k2 | 60 | 9 | 5 | 0.6496 | 0.067 (30) | 0.067 (30) | gsm8k 80, humaneval 91 |
| d4_k3 | 60 | 8 | 1 | 0.6707 | 0.067 (30) | 0.067 (30) | gsm8k 80, humaneval 83 |

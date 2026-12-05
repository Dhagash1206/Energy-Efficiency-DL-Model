# T4 1B, 200 held-out prompts x 2 repeats, lean ordinary baseline, incl. cost-model controller, HumanEval scored (exploratory)

Exploratory. Token cap 256; energy = `dynamic_energy_j`. Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); 95 % CI from a prompt bootstrap.

| Config | Dataset | View | Ratio | 95 % CI | Verdict |
|---|---|---|---:|---|---|
| d4_k2 | all | all_runs | 0.888 | 0.862–0.918 | candidate better |
| d4_k2 | all | no_cap | 1.006 | 0.982–1.032 | equivalent within +/-3% |
| d4_k2 | gsm8k | all_runs | 0.934 | 0.891–0.983 | candidate better |
| d4_k2 | gsm8k | no_cap | 1.041 | 1.010–1.072 | candidate worse |
| d4_k2 | humaneval | all_runs | 0.843 | 0.815–0.879 | candidate better |
| d4_k2 | humaneval | no_cap | 0.956 | 0.923–0.995 | candidate better |
| d4_k3 | all | all_runs | 0.918 | 0.880–0.962 | candidate better |
| d4_k3 | all | no_cap | 1.085 | 1.053–1.120 | candidate worse |
| d4_k3 | gsm8k | all_runs | 0.991 | 0.933–1.058 | inconclusive |
| d4_k3 | gsm8k | no_cap | 1.140 | 1.101–1.179 | candidate worse |
| d4_k3 | humaneval | all_runs | 0.844 | 0.804–0.896 | candidate better |
| d4_k3 | humaneval | no_cap | 1.008 | 0.963–1.062 | inconclusive |
| d4_km6 | all | all_runs | 0.877 | 0.844–0.913 | candidate better |
| d4_km6 | all | no_cap | 1.004 | 0.983–1.026 | equivalent within +/-3% |
| d4_km6 | gsm8k | all_runs | 0.922 | 0.878–0.970 | candidate better |
| d4_km6 | gsm8k | no_cap | 1.024 | 0.996–1.050 | inconclusive |
| d4_km6 | humaneval | all_runs | 0.833 | 0.790–0.883 | candidate better |
| d4_km6 | humaneval | no_cap | 0.977 | 0.948–1.009 | inconclusive |

| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| d0_k0 | 400 | 64 | 0 | 0.7724 | 0.030 (100) | 0.060 (100) | gsm8k 87, humaneval 90 |
| d4_k2 | 400 | 66 | 22 | 0.6862 | 0.030 (100) | 0.060 (100) | gsm8k 88, humaneval 93 |
| d4_k3 | 400 | 64 | 6 | 0.7093 | 0.030 (100) | 0.060 (100) | gsm8k 87, humaneval 90 |
| d4_km6 | 400 | 66 | 16 | 0.6777 | 0.030 (100) | 0.060 (100) | gsm8k 88, humaneval 93 |

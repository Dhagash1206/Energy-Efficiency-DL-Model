# T4 1B, 200 held-out prompts x 2 repeats, reduced draft vocabulary (8192), HumanEval scored (exploratory)

Exploratory. Token cap 256; energy = `dynamic_energy_j`. Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); 95 % CI from a prompt bootstrap.

| Config | Dataset | View | Ratio | 95 % CI | Verdict |
|---|---|---|---:|---|---|
| d4_k2 | all | all_runs | 0.851 | 0.825–0.881 | candidate better |
| d4_k2 | all | no_cap | 0.946 | 0.924–0.970 | candidate better |
| d4_k2 | gsm8k | all_runs | 0.910 | 0.872–0.953 | candidate better |
| d4_k2 | gsm8k | no_cap | 0.984 | 0.957–1.011 | inconclusive |
| d4_k2 | humaneval | all_runs | 0.793 | 0.763–0.827 | candidate better |
| d4_k2 | humaneval | no_cap | 0.893 | 0.863–0.926 | candidate better |
| d4_k3 | all | all_runs | 0.867 | 0.832–0.907 | candidate better |
| d4_k3 | all | no_cap | 1.001 | 0.971–1.033 | equivalent within +/-3% |
| d4_k3 | gsm8k | all_runs | 0.951 | 0.902–1.006 | inconclusive |
| d4_k3 | gsm8k | no_cap | 1.057 | 1.023–1.090 | candidate worse |
| d4_k3 | humaneval | all_runs | 0.781 | 0.741–0.831 | candidate better |
| d4_k3 | humaneval | no_cap | 0.924 | 0.882–0.972 | candidate better |

| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| d0_k0 | 400 | 64 | 0 | 0.7509 | 0.030 (100) | 0.060 (100) | gsm8k 87, humaneval 90 |
| d4_k2 | 400 | 66 | 22 | 0.6389 | 0.030 (100) | 0.060 (100) | gsm8k 88, humaneval 93 |
| d4_k3 | 400 | 64 | 6 | 0.6512 | 0.030 (100) | 0.060 (100) | gsm8k 87, humaneval 90 |

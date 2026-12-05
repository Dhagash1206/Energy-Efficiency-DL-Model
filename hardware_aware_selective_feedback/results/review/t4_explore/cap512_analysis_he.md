# T4 1B held-out, 512-token cap (exploratory)

Exploratory. Token cap 512; energy = `dynamic_energy_j`. Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); 95 % CI from a prompt bootstrap.

| Config | Dataset | View | Ratio | 95 % CI | Verdict |
|---|---|---|---:|---|---|
| d4_k2 | all | all_runs | 0.738 | 0.695–0.809 | candidate better |
| d4_k2 | all | no_cap | 0.918 | 0.881–0.956 | candidate better |
| d4_k2 | gsm8k | all_runs | 0.788 | 0.718–0.915 | candidate better |
| d4_k2 | gsm8k | no_cap | 0.921 | 0.872–0.973 | candidate better |
| d4_k2 | humaneval | all_runs | 0.700 | 0.657–0.794 | candidate better |
| d4_k2 | humaneval | no_cap | 0.912 | 0.862–0.976 | candidate better |
| d4_k3 | all | all_runs | 0.752 | 0.690–0.857 | candidate better |
| d4_k3 | all | no_cap | 0.992 | 0.947–1.040 | inconclusive |
| d4_k3 | gsm8k | all_runs | 0.820 | 0.719–1.012 | inconclusive |
| d4_k3 | gsm8k | no_cap | 1.021 | 0.959–1.083 | inconclusive |
| d4_k3 | humaneval | all_runs | 0.693 | 0.633–0.838 | candidate better |
| d4_k3 | humaneval | no_cap | 0.949 | 0.895–1.025 | inconclusive |

| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| d0_k0 | 60 | 8 | 0 | 0.7545 | 0.067 (30) | 0.067 (30) | gsm8k 105, humaneval 126 |
| d4_k2 | 60 | 9 | 5 | 0.5564 | 0.067 (30) | 0.067 (30) | gsm8k 106, humaneval 143 |
| d4_k3 | 60 | 8 | 1 | 0.5677 | 0.067 (30) | 0.067 (30) | gsm8k 106, humaneval 126 |

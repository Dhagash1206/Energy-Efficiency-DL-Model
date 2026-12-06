# RTX 4060 Laptop held-out, 512-token cap (exploratory)

Exploratory. Token cap 512; energy = `dynamic_energy_j`. Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); 95 % CI from a prompt bootstrap.

| Config | Dataset | View | Ratio | 95 % CI | Verdict |
|---|---|---|---:|---|---|
| d4_k2 | all | all_runs | 0.755 | 0.705–0.834 | candidate better |
| d4_k2 | all | no_cap | 0.892 | 0.854–0.934 | candidate better |
| d4_k2 | gsm8k | all_runs | 0.787 | 0.715–0.909 | candidate better |
| d4_k2 | gsm8k | no_cap | 0.908 | 0.855–0.961 | candidate better |
| d4_k2 | humaneval | all_runs | 0.714 | 0.665–0.827 | candidate better |
| d4_k2 | humaneval | no_cap | 0.866 | 0.822–0.931 | candidate better |

| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| d0_k0 | 60 | 9 | 3 | 0.7783 | 0.067 (30) | n/a | gsm8k 105, humaneval 143 |
| d4_k2 | 60 | 8 | 2 | 0.5875 | 0.067 (30) | n/a | gsm8k 106, humaneval 126 |

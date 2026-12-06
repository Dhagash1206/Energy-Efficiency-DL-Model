# RTX 4060 Laptop held-out, lean ordinary baseline (exploratory)

Exploratory. Token cap 256; energy = `dynamic_energy_j`. Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); 95 % CI from a prompt bootstrap.

| Config | Dataset | View | Ratio | 95 % CI | Verdict |
|---|---|---|---:|---|---|
| d4_k2 | all | all_runs | 0.846 | 0.796–0.913 | candidate better |
| d4_k2 | all | no_cap | 0.936 | 0.887–0.983 | candidate better |
| d4_k2 | gsm8k | all_runs | 0.863 | 0.799–0.945 | candidate better |
| d4_k2 | gsm8k | no_cap | 0.931 | 0.866–0.996 | candidate better |
| d4_k2 | humaneval | all_runs | 0.821 | 0.753–0.930 | candidate better |
| d4_k2 | humaneval | no_cap | 0.945 | 0.876–1.021 | inconclusive |

| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| d0_k0 | 60 | 9 | 0 | 0.6751 | 0.067 (30) | n/a | gsm8k 81, humaneval 91 |
| d4_k2 | 60 | 8 | 2 | 0.5713 | 0.067 (30) | n/a | gsm8k 80, humaneval 83 |

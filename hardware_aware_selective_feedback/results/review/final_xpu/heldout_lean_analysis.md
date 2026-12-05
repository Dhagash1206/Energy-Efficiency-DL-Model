# Intel Arc iGPU held-out, lean ordinary baseline (exploratory)

Exploratory. Token cap 256; energy = `dynamic_energy_j`. Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); 95 % CI from a prompt bootstrap.

| Config | Dataset | View | Ratio | 95 % CI | Verdict |
|---|---|---|---:|---|---|
| d4_k2 | all | all_runs | 0.816 | 0.764–0.890 | candidate better |
| d4_k2 | all | no_cap | 0.885 | 0.819–0.956 | candidate better |
| d4_k2 | gsm8k | all_runs | 0.849 | 0.774–0.945 | candidate better |
| d4_k2 | gsm8k | no_cap | 0.916 | 0.849–0.982 | candidate better |
| d4_k2 | humaneval | all_runs | 0.773 | 0.719–0.879 | candidate better |
| d4_k2 | humaneval | no_cap | 0.849 | 0.766–0.961 | candidate better |

| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| d0_k0 | 30 | 5 | 0 | 2.1767 | 0.133 (15) | n/a | gsm8k 79, humaneval 117 |
| d4_k2 | 30 | 4 | 14 | 1.7768 | 0.133 (15) | n/a | gsm8k 89, humaneval 89 |

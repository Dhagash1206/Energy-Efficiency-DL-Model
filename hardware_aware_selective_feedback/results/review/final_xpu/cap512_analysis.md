# Intel Arc iGPU held-out, 512-token cap (exploratory)

Exploratory. Token cap 512; energy = `dynamic_energy_j`. Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); 95 % CI from a prompt bootstrap.

| Config | Dataset | View | Ratio | 95 % CI | Verdict |
|---|---|---|---:|---|---|
| d4_k2 | all | all_runs | 0.781 | 0.711–0.898 | candidate better |
| d4_k2 | all | no_cap | 0.884 | 0.807–0.977 | candidate better |
| d4_k2 | gsm8k | all_runs | 0.835 | 0.725–1.003 | inconclusive |
| d4_k2 | gsm8k | no_cap | 0.961 | 0.858–1.063 | inconclusive |
| d4_k2 | humaneval | all_runs | 0.720 | 0.663–0.874 | candidate better |
| d4_k2 | humaneval | no_cap | 0.799 | 0.733–0.916 | candidate better |

| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| d0_k0 | 30 | 5 | 0 | 2.1538 | 0.133 (15) | n/a | gsm8k 96, humaneval 185 |
| d4_k2 | 30 | 4 | 14 | 1.6813 | 0.133 (15) | n/a | gsm8k 123, humaneval 124 |

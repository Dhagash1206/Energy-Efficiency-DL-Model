# Llama2-7B on the T4, held-out (exploratory, H9)

Exploratory. Token cap 256; energy = `dynamic_energy_j`. Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); 95 % CI from a prompt bootstrap.

| Config | Dataset | View | Ratio | 95 % CI | Verdict |
|---|---|---|---:|---|---|
| d4_k3 | all | all_runs | 0.371 | 0.342–0.405 | candidate better |
| d4_k3 | all | no_cap | 0.423 | 0.392–0.455 | candidate better |
| d4_k3 | gsm8k | all_runs | 0.417 | 0.387–0.455 | candidate better |
| d4_k3 | gsm8k | no_cap | 0.473 | 0.437–0.510 | candidate better |
| d4_k3 | humaneval | all_runs | 0.292 | 0.267–0.330 | candidate better |
| d4_k3 | humaneval | no_cap | 0.343 | 0.323–0.368 | candidate better |
| d8_k3 | all | all_runs | 0.396 | 0.370–0.427 | candidate better |
| d8_k3 | all | no_cap | 0.442 | 0.418–0.468 | candidate better |
| d8_k3 | gsm8k | all_runs | 0.431 | 0.401–0.466 | candidate better |
| d8_k3 | gsm8k | no_cap | 0.473 | 0.440–0.507 | candidate better |
| d8_k3 | humaneval | all_runs | 0.337 | 0.310–0.379 | candidate better |
| d8_k3 | humaneval | no_cap | 0.393 | 0.373–0.420 | candidate better |

| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| d0_k0 | 60 | 14 | 0 | 4.8546 | 0.167 (30) | 0.000 (30) | gsm8k 143, humaneval 80 |
| d4_k3 | 60 | 13 | 3 | 1.7989 | 0.133 (30) | 0.000 (30) | gsm8k 142, humaneval 77 |
| d8_k3 | 60 | 13 | 5 | 1.9213 | 0.133 (30) | 0.000 (30) | gsm8k 142, humaneval 77 |

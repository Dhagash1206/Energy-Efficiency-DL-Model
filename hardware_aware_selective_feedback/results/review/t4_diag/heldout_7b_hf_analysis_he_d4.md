# Llama2-7B on the T4, held-out, lean ordinary baseline (exploratory; D4 space restored)

Exploratory. Token cap 256; energy = `dynamic_energy_j`. Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); 95 % CI from a prompt bootstrap.

| Config | Dataset | View | Ratio | 95 % CI | Verdict |
|---|---|---|---:|---|---|
| d4_k3 | all | all_runs | 0.652 | 0.611–0.699 | candidate better |
| d4_k3 | all | no_cap | 0.740 | 0.701–0.777 | candidate better |
| d4_k3 | gsm8k | all_runs | 0.706 | 0.665–0.756 | candidate better |
| d4_k3 | gsm8k | no_cap | 0.800 | 0.768–0.834 | candidate better |
| d4_k3 | humaneval | all_runs | 0.548 | 0.501–0.618 | candidate better |
| d4_k3 | humaneval | no_cap | 0.636 | 0.600–0.684 | candidate better |
| d8_k3 | all | all_runs | 0.675 | 0.641–0.714 | candidate better |
| d8_k3 | all | no_cap | 0.750 | 0.722–0.778 | candidate better |
| d8_k3 | gsm8k | all_runs | 0.714 | 0.678–0.757 | candidate better |
| d8_k3 | gsm8k | no_cap | 0.792 | 0.766–0.822 | candidate better |
| d8_k3 | humaneval | all_runs | 0.600 | 0.556–0.667 | candidate better |
| d8_k3 | humaneval | no_cap | 0.678 | 0.645–0.719 | candidate better |

| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| d0_k0 | 60 | 14 | 0 | 2.7221 | 0.167 (30) | 0.100 (30) | gsm8k 143, humaneval 80 |
| d4_k3 | 60 | 13 | 3 | 1.7743 | 0.133 (30) | 0.100 (30) | gsm8k 142, humaneval 77 |
| d8_k3 | 60 | 13 | 5 | 1.8370 | 0.133 (30) | 0.100 (30) | gsm8k 142, humaneval 77 |

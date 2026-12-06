# CodeLlama-7B LayerSkip on the T4, held-out, lean ordinary baseline, HumanEval scored (exploratory)

Exploratory. Token cap 256; energy = `dynamic_energy_j`. Ratio = J/token of the configuration / J/token of ordinary decoding (below 1 = saves energy); 95 % CI from a prompt bootstrap.

| Config | Dataset | View | Ratio | 95 % CI | Verdict |
|---|---|---|---:|---|---|
| d4_k3 | all | all_runs | 0.665 | 0.627–0.706 | candidate better |
| d4_k3 | all | no_cap | 0.740 | 0.702–0.776 | candidate better |
| d4_k3 | gsm8k | all_runs | 0.680 | 0.635–0.730 | candidate better |
| d4_k3 | gsm8k | no_cap | 0.801 | 0.772–0.831 | candidate better |
| d4_k3 | humaneval | all_runs | 0.618 | 0.574–0.683 | candidate better |
| d4_k3 | humaneval | no_cap | 0.664 | 0.633–0.711 | candidate better |
| d4_km6 | all | all_runs | 0.658 | 0.613–0.704 | candidate better |
| d4_km6 | all | no_cap | 0.734 | 0.698–0.767 | candidate better |
| d4_km6 | gsm8k | all_runs | 0.672 | 0.619–0.728 | candidate better |
| d4_km6 | gsm8k | no_cap | 0.786 | 0.763–0.813 | candidate better |
| d4_km6 | humaneval | all_runs | 0.612 | 0.559–0.693 | candidate better |
| d4_km6 | humaneval | no_cap | 0.670 | 0.632–0.719 | candidate better |

| Policy | Requests | Capped | Mismatches | J/token | GSM8K accuracy | HumanEval pass@1 | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| d0_k0 | 60 | 16 | 0 | 2.6192 | 0.167 (30) | 0.200 (30) | gsm8k 169, humaneval 58 |
| d4_k3 | 60 | 16 | 3 | 1.7414 | 0.167 (30) | 0.200 (30) | gsm8k 169, humaneval 59 |
| d4_km6 | 60 | 17 | 3 | 1.7233 | 0.167 (30) | 0.200 (30) | gsm8k 174, humaneval 58 |

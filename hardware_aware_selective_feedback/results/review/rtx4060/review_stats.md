# Review statistics: equivalence, permutation tests, boundary sensitivity

Differences are baseline minus candidate (positive = candidate saves). Clusters are
prompts (per report). p = exact/MC sign-flip permutation test on cluster means.
TOST uses a +/- margin of 3% of the baseline mean; MDE = smallest difference
detectable with 80% power at this sample size.

## Primary metric (analysis_plan.md section 2): J/token = total energy / total tokens

Ratio candidate / baseline (< 1 = candidate saves). 95 % CI by prompt bootstrap;
equivalent = 90 % CI inside 1 +/- 3%; p = bootstrap, Holm over the family.

### Dynamic energy (idle subtracted), primary

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 60 | 0.828 | +17.2% | [0.775, 0.892] | 0.0000 | candidate better |
| `adaptive` vs `fixed` | 60 | 1.216 | -21.6% | [1.131, 1.297] | 0.0000 | candidate worse |
| `bandit` vs `fixed` | 60 | 1.211 | -21.1% | [1.129, 1.289] | 0.0000 | candidate worse |
| `thompson` vs `fixed` | 60 | 1.198 | -19.8% | [1.116, 1.277] | 0.0000 | candidate worse |
| `exp3` vs `fixed` | 60 | 1.203 | -20.3% | [1.117, 1.284] | 0.0000 | candidate worse |
| `dynamic_k` vs `fixed` | 60 | 1.058 | -5.8% | [1.027, 1.089] | 0.0000 | candidate worse |
| `frozen_context` vs `fixed` | 60 | 1.181 | -18.1% | [1.148, 1.213] | 0.0000 | candidate worse |
| `del` vs `fixed` | 60 | 1.128 | -12.8% | [1.063, 1.191] | 0.0010 | candidate worse |

### Raw GPU board energy

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 60 | 0.819 | +18.1% | [0.768, 0.881] | 0.0000 | candidate better |
| `adaptive` vs `fixed` | 60 | 1.231 | -23.1% | [1.145, 1.313] | 0.0000 | candidate worse |
| `bandit` vs `fixed` | 60 | 1.223 | -22.3% | [1.142, 1.299] | 0.0000 | candidate worse |
| `thompson` vs `fixed` | 60 | 1.215 | -21.5% | [1.132, 1.293] | 0.0000 | candidate worse |
| `exp3` vs `fixed` | 60 | 1.219 | -21.9% | [1.133, 1.300] | 0.0000 | candidate worse |
| `dynamic_k` vs `fixed` | 60 | 1.057 | -5.7% | [1.029, 1.087] | 0.0000 | candidate worse |
| `frozen_context` vs `fixed` | 60 | 1.183 | -18.3% | [1.153, 1.212] | 0.0000 | candidate worse |
| `del` vs `fixed` | 60 | 1.124 | -12.4% | [1.059, 1.186] | 0.0010 | candidate worse |

### Dynamic energy, requests that hit the token cap excluded (H10)

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 53 | 0.903 | +9.7% | [0.862, 0.944] | 0.0000 | candidate better |
| `adaptive` vs `fixed` | 53 | 1.120 | -12.0% | [1.073, 1.172] | 0.0000 | candidate worse |
| `bandit` vs `fixed` | 53 | 1.123 | -12.3% | [1.074, 1.174] | 0.0000 | candidate worse |
| `thompson` vs `fixed` | 53 | 1.103 | -10.3% | [1.052, 1.154] | 0.0000 | candidate worse |
| `exp3` vs `fixed` | 53 | 1.107 | -10.7% | [1.062, 1.156] | 0.0000 | candidate worse |
| `dynamic_k` vs `fixed` | 54 | 1.081 | -8.1% | [1.048, 1.112] | 0.0000 | candidate worse |
| `frozen_context` vs `fixed` | 54 | 1.162 | -16.2% | [1.126, 1.201] | 0.0000 | candidate worse |
| `del` vs `fixed` | 53 | 1.192 | -19.2% | [1.154, 1.231] | 0.0000 | candidate worse |

## Secondary: per-request differences (mean over prompts)

| Metric | Candidate vs baseline | Clusters | Mean diff | Saving | 95% CI | Max saving (1-sided 95%) | p | MDE | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| energy_j | `fixed` vs `ordinary` | 60 | +22.3496 | +22.5% | [+11.9836, +35.5198] | +33.1% | 0.0000 | 16.8769 | candidate better (significant) |
| energy_j | `adaptive` vs `ordinary` | 60 | -0.7628 | -0.8% | [-2.0984, +0.4910] | +0.3% | 0.2615 | 1.8591 | equivalent within +/-3% |
| energy_j | `adaptive` vs `fixed` | 60 | -23.1124 | -30.0% | [-36.3609, -12.9305] | -18.5% | 0.0000 | 16.9137 | candidate worse (significant) |
| energy_j | `bandit` vs `fixed` | 60 | -22.4752 | -29.1% | [-35.3966, -12.2774] | -17.9% | 0.0000 | 16.3991 | candidate worse (significant) |
| energy_j | `frozen_context` vs `fixed` | 60 | -14.1948 | -18.4% | [-17.5739, -10.9151] | -15.0% | 0.0000 | 4.7037 | candidate worse (significant) |
| energy_j | `del` vs `fixed` | 60 | -14.3235 | -18.6% | [-20.9148, -9.2583] | -12.7% | 0.0000 | 8.6066 | candidate worse (significant) |
| energy_j_per_token | `fixed` vs `ordinary` | 60 | +0.0981 | +7.4% | [+0.0270, +0.1642] | +11.7% | 0.0069 | 0.0985 | candidate better (significant) |
| energy_j_per_token | `adaptive` vs `ordinary` | 60 | -0.0103 | -0.8% | [-0.0325, +0.0103] | +0.5% | 0.3514 | 0.0303 | equivalent within +/-3% |
| energy_j_per_token | `adaptive` vs `fixed` | 60 | -0.1083 | -8.8% | [-0.1765, -0.0324] | -4.0% | 0.0047 | 0.1026 | candidate worse (significant) |
| energy_j_per_token | `bandit` vs `fixed` | 60 | -0.1058 | -8.6% | [-0.1690, -0.0343] | -4.0% | 0.0021 | 0.0963 | candidate worse (significant) |
| energy_j_per_token | `frozen_context` vs `fixed` | 60 | -0.2284 | -18.5% | [-0.2738, -0.1838] | -15.5% | 0.0000 | 0.0641 | candidate worse (significant) |
| energy_j_per_token | `del` vs `fixed` | 60 | -0.1805 | -14.7% | [-0.2349, -0.1166] | -10.3% | 0.0000 | 0.0866 | candidate worse (significant) |
| latency_s | `fixed` vs `ordinary` | 60 | +0.4268 | +24.4% | [+0.2395, +0.6700] | +35.6% | 0.0000 | 0.3100 | candidate better (significant) |
| latency_s | `adaptive` vs `ordinary` | 60 | -0.0171 | -1.0% | [-0.0403, +0.0030] | +0.0% | 0.1357 | 0.0313 | equivalent within +/-3% |
| latency_s | `adaptive` vs `fixed` | 60 | -0.4439 | -33.6% | [-0.6911, -0.2514] | -21.0% | 0.0000 | 0.3164 | candidate worse (significant) |
| latency_s | `bandit` vs `fixed` | 60 | -0.4234 | -32.1% | [-0.6640, -0.2395] | -19.9% | 0.0000 | 0.3043 | candidate worse (significant) |
| latency_s | `frozen_context` vs `fixed` | 60 | -0.2475 | -18.8% | [-0.3070, -0.1931] | -15.4% | 0.0000 | 0.0802 | candidate worse (significant) |
| latency_s | `del` vs `fixed` | 60 | -0.2309 | -17.5% | [-0.3498, -0.1369] | -11.3% | 0.0000 | 0.1571 | candidate worse (significant) |
| cpu_plus_gpu_j | `fixed` vs `ordinary` | 60 | +31.4252 | +23.2% | [+17.2515, +49.5979] | +34.1% | 0.0000 | 23.1539 | candidate better (significant) |
| cpu_plus_gpu_j | `adaptive` vs `ordinary` | 60 | -0.9625 | -0.7% | [-2.8018, +0.7710] | +0.4% | 0.3022 | 2.5565 | equivalent within +/-3% |
| cpu_plus_gpu_j | `adaptive` vs `fixed` | 60 | -32.3877 | -31.2% | [-50.7424, -18.1507] | -19.3% | 0.0000 | 23.4121 | candidate worse (significant) |
| cpu_plus_gpu_j | `bandit` vs `fixed` | 60 | -31.3981 | -30.2% | [-49.2083, -17.5414] | -18.8% | 0.0000 | 22.4259 | candidate worse (significant) |
| cpu_plus_gpu_j | `frozen_context` vs `fixed` | 60 | -19.7958 | -19.1% | [-24.4421, -15.3885] | -15.6% | 0.0000 | 6.4201 | candidate worse (significant) |
| cpu_plus_gpu_j | `del` vs `fixed` | 60 | -18.8193 | -18.1% | [-27.8169, -11.7533] | -12.1% | 0.0000 | 11.7980 | candidate worse (significant) |

## Host-power sensitivity (GPU board + P_host x latency, J/request)

| P_host (W) | Candidate vs baseline | Saving | 95% CI | Verdict |
|---:|---|---:|---|---|
| 0 | `fixed` vs `ordinary` | +22.5% | [+11.984, +35.520] | candidate better (significant) |
| 0 | `adaptive` vs `ordinary` | -0.8% | [-2.098, +0.491] | equivalent within +/-3% |
| 0 | `adaptive` vs `fixed` | -30.0% | [-36.361, -12.931] | candidate worse (significant) |
| 0 | `bandit` vs `fixed` | -29.1% | [-35.397, -12.277] | candidate worse (significant) |
| 0 | `frozen_context` vs `fixed` | -18.4% | [-17.574, -10.915] | candidate worse (significant) |
| 0 | `del` vs `fixed` | -18.6% | [-20.915, -9.258] | candidate worse (significant) |
| 15 | `fixed` vs `ordinary` | +22.9% | [+15.585, +45.509] | candidate better (significant) |
| 15 | `adaptive` vs `ordinary` | -0.8% | [-2.642, +0.484] | equivalent within +/-3% |
| 15 | `adaptive` vs `fixed` | -30.7% | [-46.668, -16.682] | candidate worse (significant) |
| 15 | `bandit` vs `fixed` | -29.7% | [-45.353, -15.837] | candidate worse (significant) |
| 15 | `frozen_context` vs `fixed` | -18.5% | [-22.172, -13.842] | candidate worse (significant) |
| 15 | `del` vs `fixed` | -18.3% | [-26.185, -11.371] | candidate worse (significant) |
| 30 | `fixed` vs `ordinary` | +23.1% | [+19.186, +55.562] | candidate better (significant) |
| 30 | `adaptive` vs `ordinary` | -0.8% | [-3.197, +0.474] | equivalent within +/-3% |
| 30 | `adaptive` vs `fixed` | -31.2% | [-56.982, -20.445] | candidate worse (significant) |
| 30 | `bandit` vs `fixed` | -30.1% | [-55.295, -19.413] | candidate worse (significant) |
| 30 | `frozen_context` vs `fixed` | -18.5% | [-26.771, -16.772] | candidate worse (significant) |
| 30 | `del` vs `fixed` | -18.2% | [-31.350, -13.398] | candidate worse (significant) |
| 45 | `fixed` vs `ordinary` | +23.3% | [+22.720, +65.537] | candidate better (significant) |
| 45 | `adaptive` vs `ordinary` | -0.9% | [-3.755, +0.486] | equivalent within +/-3% |
| 45 | `adaptive` vs `fixed` | -31.6% | [-67.403, -24.280] | candidate worse (significant) |
| 45 | `bandit` vs `fixed` | -30.4% | [-65.291, -22.912] | candidate worse (significant) |
| 45 | `frozen_context` vs `fixed` | -18.6% | [-31.362, -19.737] | candidate worse (significant) |
| 45 | `del` vs `fixed` | -18.1% | [-36.541, -15.495] | candidate worse (significant) |

## Per-dataset (J/request)

### gsm8k

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 30 | +10.4% | [+3.836, +16.255] | 0.0011 | candidate better (significant) |
| `adaptive` vs `ordinary` | 30 | -1.4% | [-3.325, +0.598] | 0.2480 | inconclusive (no difference detected; not shown equivalent) |
| `adaptive` vs `fixed` | 30 | -13.2% | [-17.699, -4.947] | 0.0000 | candidate worse (significant) |
| `bandit` vs `fixed` | 30 | -12.5% | [-17.019, -4.520] | 0.0002 | candidate worse (significant) |
| `frozen_context` vs `fixed` | 30 | -14.3% | [-14.867, -8.305] | 0.0000 | candidate worse (significant) |
| `del` vs `fixed` | 30 | -18.6% | [-19.017, -10.900] | 0.0000 | candidate worse (significant) |

### humaneval

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 30 | +32.3% | [+15.868, +59.289] | 0.0000 | candidate better (significant) |
| `adaptive` vs `ordinary` | 30 | -0.3% | [-1.892, +1.396] | 0.7349 | equivalent within +/-3% |
| `adaptive` vs `fixed` | 30 | -48.1% | [-59.272, -15.960] | 0.0000 | candidate worse (significant) |
| `bandit` vs `fixed` | 30 | -47.2% | [-58.078, -15.955] | 0.0000 | candidate worse (significant) |
| `frozen_context` vs `fixed` | 30 | -22.8% | [-22.653, -11.671] | 0.0000 | candidate worse (significant) |
| `del` vs `fixed` | 30 | -18.5% | [-26.925, -4.688] | 0.0026 | candidate worse (significant) |

## Output lengths (ordinary decoding)

| Dataset | Requests | Median tokens | Min | Max | Finish reasons |
|---|---:|---:|---:|---:|---|
| gsm8k | 60 | 61.5 | 20 | 256 | {'stop/EOS': 58, 'token cap': 2} |
| humaneval | 60 | 56.5 | 8 | 256 | {'stop/EOS': 48, 'token cap': 12} |

## GPU temperature at request end

| Policy | Mean C | Min C | Max C |
|---|---:|---:|---:|
| adaptive | 86.3 | 82 | 88 |
| always_observe | 86.4 | 84 | 90 |
| bandit | 86.5 | 84 | 90 |
| del | 86.2 | 82 | 89 |
| dynamic_k | 86.3 | 83 | 88 |
| exp3 | 86.4 | 83 | 88 |
| fixed | 86.3 | 83 | 88 |
| fixed_d12_k3 | 86.4 | 84 | 88 |
| frozen_context | 86.4 | 83 | 88 |
| never_observe | 86.3 | 81 | 88 |
| ordinary | 86.3 | 82 | 90 |
| selected_observe | 86.4 | 84 | 88 |
| thompson | 86.4 | 83 | 91 |

CPU package energy measured: True

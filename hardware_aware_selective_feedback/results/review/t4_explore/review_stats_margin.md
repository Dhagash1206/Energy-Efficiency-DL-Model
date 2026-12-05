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
| `fixed` vs `ordinary` | 60 | 0.877 | +12.3% | [0.806, 0.968] | 0.0570 | candidate better (nominal only; Holm p >= 0.05) |
| `adaptive` vs `fixed` | 60 | 1.143 | -14.3% | [1.037, 1.243] | 0.0490 | candidate worse |
| `bandit` vs `fixed` | 60 | 1.041 | -4.1% | [0.968, 1.113] | 0.5480 | inconclusive |
| `thompson` vs `fixed` | 60 | 0.994 | +0.6% | [0.926, 1.057] | 0.8345 | inconclusive |
| `exp3` vs `fixed` | 60 | 1.052 | -5.2% | [0.982, 1.118] | 0.4350 | inconclusive |
| `dynamic_k` vs `fixed` | 60 | 0.970 | +3.0% | [0.946, 0.994] | 0.0725 | candidate better (nominal only; Holm p >= 0.05) |
| `frozen_context` vs `fixed` | 60 | 1.063 | -6.3% | [1.005, 1.110] | 0.1240 | candidate worse (nominal only; Holm p >= 0.05) |
| `del` vs `fixed` | 60 | 1.082 | -8.2% | [1.046, 1.119] | 0.0040 | candidate worse |

### Raw GPU board energy

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 60 | 0.878 | +12.2% | [0.808, 0.968] | 0.0455 | candidate better |
| `adaptive` vs `fixed` | 60 | 1.140 | -14.0% | [1.035, 1.237] | 0.0455 | candidate worse |
| `bandit` vs `fixed` | 60 | 1.039 | -3.9% | [0.967, 1.108] | 0.5890 | inconclusive |
| `thompson` vs `fixed` | 60 | 0.989 | +1.1% | [0.922, 1.051] | 0.7230 | inconclusive |
| `exp3` vs `fixed` | 60 | 1.048 | -4.8% | [0.980, 1.112] | 0.5145 | inconclusive |
| `dynamic_k` vs `fixed` | 60 | 0.972 | +2.8% | [0.949, 0.995] | 0.0925 | candidate better (nominal only; Holm p >= 0.05) |
| `frozen_context` vs `fixed` | 60 | 1.063 | -6.3% | [1.005, 1.109] | 0.1180 | candidate worse (nominal only; Holm p >= 0.05) |
| `del` vs `fixed` | 60 | 1.090 | -9.0% | [1.054, 1.126] | 0.0000 | candidate worse |

### Dynamic energy, requests that hit the token cap excluded (H10)

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 54 | 1.003 | -0.3% | [0.950, 1.060] | 1.0000 | inconclusive |
| `adaptive` vs `fixed` | 54 | 0.999 | +0.1% | [0.947, 1.055] | 1.0000 | inconclusive |
| `bandit` vs `fixed` | 53 | 0.965 | +3.5% | [0.927, 1.005] | 0.3260 | inconclusive |
| `thompson` vs `fixed` | 53 | 0.926 | +7.4% | [0.892, 0.963] | 0.0000 | candidate better |
| `exp3` vs `fixed` | 53 | 0.982 | +1.8% | [0.947, 1.020] | 1.0000 | inconclusive |
| `dynamic_k` vs `fixed` | 54 | 0.968 | +3.2% | [0.939, 0.994] | 0.0850 | candidate better (nominal only; Holm p >= 0.05) |
| `frozen_context` vs `fixed` | 53 | 1.042 | -4.2% | [1.013, 1.073] | 0.0270 | candidate worse |
| `del` vs `fixed` | 54 | 1.112 | -11.2% | [1.084, 1.139] | 0.0000 | candidate worse |

## Secondary: per-request differences (mean over prompts)

| Metric | Candidate vs baseline | Clusters | Mean diff | Saving | 95% CI | Max saving (1-sided 95%) | p | MDE | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| energy_j | `fixed` vs `ordinary` | 60 | +12.8184 | +12.0% | [+2.6809, +24.6853] | +21.2% | 0.0256 | 15.8258 | candidate better (significant) |
| energy_j | `adaptive` vs `ordinary` | 60 | -0.0474 | -0.0% | [-0.8119, +0.6730] | +0.6% | 0.9038 | 1.0709 | equivalent within +/-3% |
| energy_j | `adaptive` vs `fixed` | 60 | -12.8657 | -13.7% | [-24.5949, -2.8327] | -4.4% | 0.0234 | 15.7072 | candidate worse (significant) |
| energy_j | `bandit` vs `fixed` | 60 | -8.8291 | -9.4% | [-21.0097, +0.3457] | -0.8% | 0.1151 | 15.6390 | inconclusive (no difference detected; not shown equivalent) |
| energy_j | `frozen_context` vs `fixed` | 60 | -11.2585 | -12.0% | [-20.7619, -4.6481] | -5.8% | 0.0001 | 11.8264 | candidate worse (significant) |
| energy_j | `del` vs `fixed` | 60 | -8.3365 | -8.9% | [-11.5588, -4.9459] | -5.8% | 0.0000 | 4.7413 | candidate worse (significant) |
| energy_j_per_token | `fixed` vs `ordinary` | 60 | -0.0604 | -4.1% | [-0.1728, +0.0435] | +1.8% | 0.2806 | 0.1536 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `adaptive` vs `ordinary` | 60 | -0.0057 | -0.4% | [-0.0179, +0.0060] | +0.3% | 0.3624 | 0.0175 | equivalent within +/-3% |
| energy_j_per_token | `adaptive` vs `fixed` | 60 | +0.0546 | +3.6% | [-0.0480, +0.1651] | +9.5% | 0.3221 | 0.1509 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `bandit` vs `fixed` | 60 | +0.1049 | +6.9% | [+0.0269, +0.1922] | +11.5% | 0.0111 | 0.1177 | candidate better (significant) |
| energy_j_per_token | `frozen_context` vs `fixed` | 60 | -0.0617 | -4.1% | [-0.1209, +0.0126] | +0.0% | 0.0708 | 0.0969 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `del` vs `fixed` | 60 | -0.1295 | -8.5% | [-0.1769, -0.0788] | -5.8% | 0.0000 | 0.0698 | candidate worse (significant) |
| latency_s | `fixed` vs `ordinary` | 60 | +0.1930 | +11.9% | [+0.0401, +0.3734] | +21.0% | 0.0250 | 0.2374 | candidate better (significant) |
| latency_s | `adaptive` vs `ordinary` | 60 | +0.0039 | +0.2% | [-0.0046, +0.0136] | +0.8% | 0.4250 | 0.0133 | equivalent within +/-3% |
| latency_s | `adaptive` vs `fixed` | 60 | -0.1891 | -13.2% | [-0.3630, -0.0387] | -4.2% | 0.0251 | 0.2330 | candidate worse (significant) |
| latency_s | `bandit` vs `fixed` | 60 | -0.1288 | -9.0% | [-0.3123, +0.0089] | -0.5% | 0.1263 | 0.2340 | inconclusive (no difference detected; not shown equivalent) |
| latency_s | `frozen_context` vs `fixed` | 60 | -0.1708 | -12.0% | [-0.3167, -0.0717] | -5.7% | 0.0001 | 0.1812 | candidate worse (significant) |
| latency_s | `del` vs `fixed` | 60 | -0.1407 | -9.9% | [-0.1906, -0.0891] | -6.8% | 0.0000 | 0.0735 | candidate worse (significant) |

## Host-power sensitivity (GPU board + P_host x latency, J/request)

| P_host (W) | Candidate vs baseline | Saving | 95% CI | Verdict |
|---:|---|---:|---|---|
| 0 | `fixed` vs `ordinary` | +12.0% | [+2.681, +24.685] | candidate better (significant) |
| 0 | `adaptive` vs `ordinary` | -0.0% | [-0.812, +0.673] | equivalent within +/-3% |
| 0 | `adaptive` vs `fixed` | -13.7% | [-24.595, -2.833] | candidate worse (significant) |
| 0 | `bandit` vs `fixed` | -9.4% | [-21.010, +0.346] | inconclusive (no difference detected; not shown equivalent) |
| 0 | `frozen_context` vs `fixed` | -12.0% | [-20.762, -4.648] | candidate worse (significant) |
| 0 | `del` vs `fixed` | -8.9% | [-11.559, -4.946] | candidate worse (significant) |
| 15 | `fixed` vs `ordinary` | +12.0% | [+3.347, +30.360] | candidate better (significant) |
| 15 | `adaptive` vs `ordinary` | +0.0% | [-0.848, +0.836] | equivalent within +/-3% |
| 15 | `adaptive` vs `fixed` | -13.6% | [-30.057, -3.405] | candidate worse (significant) |
| 15 | `bandit` vs `fixed` | -9.3% | [-25.654, +0.529] | inconclusive (no difference detected; not shown equivalent) |
| 15 | `frozen_context` vs `fixed` | -12.0% | [-25.515, -5.757] | candidate worse (significant) |
| 15 | `del` vs `fixed` | -9.1% | [-14.432, -6.276] | candidate worse (significant) |
| 30 | `fixed` vs `ordinary` | +12.0% | [+3.946, +35.869] | candidate better (significant) |
| 30 | `adaptive` vs `ordinary` | +0.0% | [-0.892, +1.014] | equivalent within +/-3% |
| 30 | `adaptive` vs `fixed` | -13.6% | [-35.616, -3.971] | candidate worse (significant) |
| 30 | `bandit` vs `fixed` | -9.3% | [-30.327, +0.677] | inconclusive (no difference detected; not shown equivalent) |
| 30 | `frozen_context` vs `fixed` | -12.0% | [-30.237, -6.841] | candidate worse (significant) |
| 30 | `del` vs `fixed` | -9.2% | [-17.312, -7.619] | candidate worse (significant) |
| 45 | `fixed` vs `ordinary` | +12.0% | [+4.582, +41.356] | candidate better (significant) |
| 45 | `adaptive` vs `ordinary` | +0.1% | [-0.938, +1.191] | equivalent within +/-3% |
| 45 | `adaptive` vs `fixed` | -13.5% | [-41.009, -4.540] | candidate worse (significant) |
| 45 | `bandit` vs `fixed` | -9.2% | [-35.000, +0.847] | inconclusive (no difference detected; not shown equivalent) |
| 45 | `frozen_context` vs `fixed` | -12.0% | [-34.967, -7.929] | candidate worse (significant) |
| 45 | `del` vs `fixed` | -9.3% | [-20.155, -8.952] | candidate worse (significant) |

## Per-dataset (J/request)

### gsm8k

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 30 | -2.2% | [-8.897, +6.238] | 0.6187 | inconclusive (no difference detected; not shown equivalent) |
| `adaptive` vs `ordinary` | 30 | -0.2% | [-1.334, +0.856] | 0.7127 | equivalent within +/-3% |
| `adaptive` vs `fixed` | 30 | +1.9% | [-6.827, +8.717] | 0.6805 | inconclusive (no difference detected; not shown equivalent) |
| `bandit` vs `fixed` | 30 | +4.8% | [+0.779, +8.237] | 0.0185 | candidate better (significant) |
| `frozen_context` vs `fixed` | 30 | -0.7% | [-3.930, +2.549] | 0.6731 | inconclusive (no difference detected; not shown equivalent) |
| `del` vs `fixed` | 30 | -10.4% | [-13.801, -6.929] | 0.0000 | candidate worse (significant) |

### humaneval

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 30 | +23.9% | [+10.217, +48.061] | 0.0038 | candidate better (significant) |
| `adaptive` vs `ordinary` | 30 | +0.1% | [-0.897, +1.107] | 0.8302 | equivalent within +/-3% |
| `adaptive` vs `fixed` | 30 | -31.2% | [-47.627, -10.478] | 0.0042 | candidate worse (significant) |
| `bandit` vs `fixed` | 30 | -25.3% | [-44.598, -4.922] | 0.0169 | candidate worse (significant) |
| `frozen_context` vs `fixed` | 30 | -24.6% | [-39.169, -9.847] | 0.0000 | candidate worse (significant) |
| `del` vs `fixed` | 30 | -7.2% | [-11.728, -0.740] | 0.0361 | candidate worse (significant) |

## Output lengths (ordinary decoding)

| Dataset | Requests | Median tokens | Min | Max | Finish reasons |
|---|---:|---:|---:|---:|---|
| gsm8k | 60 | 61.5 | 20 | 256 | {'stop/EOS': 58, 'token cap': 2} |
| humaneval | 60 | 52.0 | 8 | 256 | {'stop/EOS': 50, 'token cap': 10} |

## GPU temperature at request end

| Policy | Mean C | Min C | Max C |
|---|---:|---:|---:|
| adaptive | 77.1 | 75 | 79 |
| always_observe | 76.9 | 75 | 79 |
| bandit | 77.2 | 76 | 79 |
| del | 77.0 | 75 | 78 |
| dynamic_k | 77.1 | 76 | 78 |
| exp3 | 77.1 | 75 | 79 |
| fixed | 77.1 | 76 | 78 |
| fixed_d12_k3 | 77.1 | 76 | 79 |
| frozen_context | 77.1 | 76 | 79 |
| never_observe | 77.1 | 76 | 79 |
| ordinary | 77.1 | 76 | 79 |
| selected_observe | 76.9 | 75 | 79 |
| thompson | 77.1 | 76 | 79 |

CPU package energy measured: False

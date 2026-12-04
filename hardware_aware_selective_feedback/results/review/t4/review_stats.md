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
| `fixed` vs `ordinary` | 60 | 0.869 | +13.1% | [0.802, 0.954] | 0.0120 | candidate better |
| `adaptive` vs `fixed` | 60 | 1.149 | -14.9% | [1.047, 1.247] | 0.0125 | candidate worse |
| `bandit` vs `fixed` | 60 | 1.144 | -14.4% | [1.040, 1.243] | 0.0200 | candidate worse |
| `thompson` vs `fixed` | 60 | 1.156 | -15.6% | [1.053, 1.256] | 0.0070 | candidate worse |
| `exp3` vs `fixed` | 60 | 1.147 | -14.7% | [1.042, 1.247] | 0.0200 | candidate worse |
| `dynamic_k` vs `fixed` | 60 | 0.978 | +2.2% | [0.954, 1.003] | 0.0895 | inconclusive |
| `frozen_context` vs `fixed` | 60 | 1.064 | -6.4% | [1.006, 1.112] | 0.0600 | candidate worse (nominal only; Holm p >= 0.05) |
| `del` vs `fixed` | 60 | 1.083 | -8.3% | [1.042, 1.124] | 0.0040 | candidate worse |

### Raw GPU board energy

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 60 | 0.873 | +12.7% | [0.805, 0.959] | 0.0150 | candidate better |
| `adaptive` vs `fixed` | 60 | 1.145 | -14.5% | [1.044, 1.242] | 0.0175 | candidate worse |
| `bandit` vs `fixed` | 60 | 1.140 | -14.0% | [1.037, 1.238] | 0.0210 | candidate worse |
| `thompson` vs `fixed` | 60 | 1.150 | -15.0% | [1.046, 1.247] | 0.0140 | candidate worse |
| `exp3` vs `fixed` | 60 | 1.145 | -14.5% | [1.041, 1.243] | 0.0180 | candidate worse |
| `dynamic_k` vs `fixed` | 60 | 0.976 | +2.4% | [0.953, 0.999] | 0.0540 | candidate better (nominal only; Holm p >= 0.05) |
| `frozen_context` vs `fixed` | 60 | 1.065 | -6.5% | [1.008, 1.111] | 0.0540 | candidate worse (nominal only; Holm p >= 0.05) |
| `del` vs `fixed` | 60 | 1.086 | -8.6% | [1.048, 1.126] | 0.0040 | candidate worse |

### Dynamic energy, requests that hit the token cap excluded (H10)

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 54 | 0.991 | +0.9% | [0.943, 1.042] | 1.0000 | inconclusive |
| `adaptive` vs `fixed` | 54 | 1.006 | -0.6% | [0.958, 1.055] | 1.0000 | inconclusive |
| `bandit` vs `fixed` | 54 | 1.002 | -0.2% | [0.951, 1.056] | 1.0000 | inconclusive |
| `thompson` vs `fixed` | 54 | 1.013 | -1.3% | [0.964, 1.064] | 1.0000 | inconclusive |
| `exp3` vs `fixed` | 54 | 1.001 | -0.1% | [0.952, 1.052] | 1.0000 | inconclusive |
| `dynamic_k` vs `fixed` | 54 | 0.980 | +2.0% | [0.949, 1.010] | 1.0000 | inconclusive |
| `frozen_context` vs `fixed` | 53 | 1.040 | -4.0% | [1.011, 1.073] | 0.0665 | candidate worse (nominal only; Holm p >= 0.05) |
| `del` vs `fixed` | 54 | 1.114 | -11.4% | [1.079, 1.148] | 0.0000 | candidate worse |

## Secondary: per-request differences (mean over prompts)

| Metric | Candidate vs baseline | Clusters | Mean diff | Saving | 95% CI | Max saving (1-sided 95%) | p | MDE | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| energy_j | `fixed` vs `ordinary` | 60 | +14.0283 | +12.5% | [+3.5706, +26.3221] | +21.5% | 0.0175 | 16.3027 | candidate better (significant) |
| energy_j | `adaptive` vs `ordinary` | 60 | +0.0590 | +0.1% | [-0.6544, +0.7416] | +0.6% | 0.8723 | 1.0282 | equivalent within +/-3% |
| energy_j | `adaptive` vs `fixed` | 60 | -13.9693 | -14.2% | [-26.3659, -3.4592] | -5.1% | 0.0187 | 16.3515 | candidate worse (significant) |
| energy_j | `bandit` vs `fixed` | 60 | -13.5165 | -13.8% | [-25.6680, -2.9534] | -4.7% | 0.0226 | 16.3662 | candidate worse (significant) |
| energy_j | `frozen_context` vs `fixed` | 60 | -12.0084 | -12.2% | [-22.0197, -5.1394] | -5.9% | 0.0001 | 12.4574 | candidate worse (significant) |
| energy_j | `del` vs `fixed` | 60 | -8.3449 | -8.5% | [-11.9143, -4.5769] | -5.2% | 0.0002 | 5.3118 | candidate worse (significant) |
| energy_j_per_token | `fixed` vs `ordinary` | 60 | -0.0535 | -3.4% | [-0.1700, +0.0558] | +2.4% | 0.3621 | 0.1603 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `adaptive` vs `ordinary` | 60 | +0.0066 | +0.4% | [-0.0050, +0.0183] | +1.1% | 0.2740 | 0.0168 | equivalent within +/-3% |
| energy_j_per_token | `adaptive` vs `fixed` | 60 | +0.0601 | +3.7% | [-0.0517, +0.1787] | +9.7% | 0.3118 | 0.1628 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `bandit` vs `fixed` | 60 | +0.0635 | +3.9% | [-0.0477, +0.1841] | +9.9% | 0.2917 | 0.1643 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `frozen_context` vs `fixed` | 60 | -0.0594 | -3.7% | [-0.1245, +0.0291] | +0.8% | 0.1324 | 0.1123 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `del` vs `fixed` | 60 | -0.1347 | -8.3% | [-0.1855, -0.0814] | -5.6% | 0.0000 | 0.0754 | candidate worse (significant) |
| latency_s | `fixed` vs `ordinary` | 60 | +0.1985 | +12.1% | [+0.0455, +0.3767] | +21.0% | 0.0208 | 0.2375 | candidate better (significant) |
| latency_s | `adaptive` vs `ordinary` | 60 | -0.0001 | -0.0% | [-0.0064, +0.0061] | +0.3% | 0.9664 | 0.0088 | equivalent within +/-3% |
| latency_s | `adaptive` vs `fixed` | 60 | -0.1986 | -13.7% | [-0.3762, -0.0454] | -4.7% | 0.0204 | 0.2367 | candidate worse (significant) |
| latency_s | `bandit` vs `fixed` | 60 | -0.1924 | -13.3% | [-0.3699, -0.0393] | -4.3% | 0.0263 | 0.2383 | candidate worse (significant) |
| latency_s | `frozen_context` vs `fixed` | 60 | -0.1775 | -12.3% | [-0.3259, -0.0774] | -6.1% | 0.0000 | 0.1827 | candidate worse (significant) |
| latency_s | `del` vs `fixed` | 60 | -0.1296 | -9.0% | [-0.1822, -0.0747] | -5.7% | 0.0001 | 0.0777 | candidate worse (significant) |

## Host-power sensitivity (GPU board + P_host x latency, J/request)

| P_host (W) | Candidate vs baseline | Saving | 95% CI | Verdict |
|---:|---|---:|---|---|
| 0 | `fixed` vs `ordinary` | +12.5% | [+3.571, +26.322] | candidate better (significant) |
| 0 | `adaptive` vs `ordinary` | +0.1% | [-0.654, +0.742] | equivalent within +/-3% |
| 0 | `adaptive` vs `fixed` | -14.2% | [-26.366, -3.459] | candidate worse (significant) |
| 0 | `bandit` vs `fixed` | -13.8% | [-25.668, -2.953] | candidate worse (significant) |
| 0 | `frozen_context` vs `fixed` | -12.2% | [-22.020, -5.139] | candidate worse (significant) |
| 0 | `del` vs `fixed` | -8.5% | [-11.914, -4.577] | candidate worse (significant) |
| 15 | `fixed` vs `ordinary` | +12.4% | [+4.237, +31.997] | candidate better (significant) |
| 15 | `adaptive` vs `ordinary` | +0.0% | [-0.707, +0.803] | equivalent within +/-3% |
| 15 | `adaptive` vs `fixed` | -14.1% | [-32.053, -4.151] | candidate worse (significant) |
| 15 | `bandit` vs `fixed` | -13.7% | [-31.246, -3.520] | candidate worse (significant) |
| 15 | `frozen_context` vs `fixed` | -12.2% | [-26.880, -6.313] | candidate worse (significant) |
| 15 | `del` vs `fixed` | -8.6% | [-14.648, -5.719] | candidate worse (significant) |
| 30 | `fixed` vs `ordinary` | +12.4% | [+4.936, +37.650] | candidate better (significant) |
| 30 | `adaptive` vs `ordinary` | +0.0% | [-0.777, +0.863] | equivalent within +/-3% |
| 30 | `adaptive` vs `fixed` | -14.1% | [-37.711, -4.835] | candidate worse (significant) |
| 30 | `bandit` vs `fixed` | -13.6% | [-36.802, -4.075] | candidate worse (significant) |
| 30 | `frozen_context` vs `fixed` | -12.2% | [-31.758, -7.474] | candidate worse (significant) |
| 30 | `del` vs `fixed` | -8.6% | [-17.391, -6.860] | candidate worse (significant) |
| 45 | `fixed` vs `ordinary` | +12.3% | [+5.621, +43.302] | candidate better (significant) |
| 45 | `adaptive` vs `ordinary` | +0.0% | [-0.842, +0.941] | equivalent within +/-3% |
| 45 | `adaptive` vs `fixed` | -14.0% | [-43.339, -5.468] | candidate worse (significant) |
| 45 | `bandit` vs `fixed` | -13.6% | [-42.414, -4.654] | candidate worse (significant) |
| 45 | `frozen_context` vs `fixed` | -12.2% | [-36.636, -8.656] | candidate worse (significant) |
| 45 | `del` vs `fixed` | -8.7% | [-20.109, -7.980] | candidate worse (significant) |

## Per-dataset (J/request)

### gsm8k

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 30 | -0.8% | [-7.696, +7.949] | 0.8628 | inconclusive (no difference detected; not shown equivalent) |
| `adaptive` vs `ordinary` | 30 | +0.3% | [-0.575, +1.252] | 0.4893 | equivalent within +/-3% |
| `adaptive` vs `fixed` | 30 | +1.1% | [-7.713, +7.991] | 0.8220 | inconclusive (no difference detected; not shown equivalent) |
| `bandit` vs `fixed` | 30 | +2.1% | [-6.881, +9.110] | 0.6614 | inconclusive (no difference detected; not shown equivalent) |
| `frozen_context` vs `fixed` | 30 | -0.5% | [-4.188, +2.661] | 0.7458 | inconclusive (no difference detected; not shown equivalent) |
| `del` vs `fixed` | 30 | -9.3% | [-13.779, -5.521] | 0.0001 | candidate worse (significant) |

### humaneval

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 30 | +23.7% | [+10.866, +50.042] | 0.0031 | candidate better (significant) |
| `adaptive` vs `ordinary` | 30 | -0.2% | [-1.312, +0.792] | 0.7157 | equivalent within +/-3% |
| `adaptive` vs `fixed` | 30 | -31.4% | [-50.031, -11.117] | 0.0028 | candidate worse (significant) |
| `bandit` vs `fixed` | 30 | -31.4% | [-49.916, -11.201] | 0.0029 | candidate worse (significant) |
| `frozen_context` vs `fixed` | 30 | -25.3% | [-41.987, -10.862] | 0.0000 | candidate worse (significant) |
| `del` vs `fixed` | 30 | -7.6% | [-12.883, -0.677] | 0.0350 | candidate worse (significant) |

## Output lengths (ordinary decoding)

| Dataset | Requests | Median tokens | Min | Max | Finish reasons |
|---|---:|---:|---:|---:|---|
| gsm8k | 60 | 61.5 | 20 | 256 | {'stop/EOS': 58, 'token cap': 2} |
| humaneval | 60 | 51.0 | 7 | 256 | {'stop/EOS': 50, 'token cap': 10} |

## GPU temperature at request end

| Policy | Mean C | Min C | Max C |
|---|---:|---:|---:|
| adaptive | 77.2 | 76 | 79 |
| always_observe | 76.8 | 75 | 78 |
| bandit | 77.3 | 76 | 78 |
| del | 77.0 | 75 | 78 |
| dynamic_k | 77.1 | 76 | 78 |
| exp3 | 77.2 | 76 | 78 |
| fixed | 77.0 | 76 | 78 |
| fixed_d12_k3 | 77.0 | 75 | 78 |
| frozen_context | 77.1 | 76 | 78 |
| never_observe | 77.0 | 75 | 78 |
| ordinary | 77.1 | 76 | 78 |
| selected_observe | 76.8 | 75 | 78 |
| thompson | 77.1 | 75 | 79 |

CPU package energy measured: False

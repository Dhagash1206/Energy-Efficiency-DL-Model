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
| `fixed` vs `ordinary` | 60 | 0.869 | +13.1% | [0.801, 0.955] | 0.0210 | candidate better |
| `adaptive` vs `fixed` | 60 | 1.024 | -2.4% | [0.949, 1.095] | 1.0000 | inconclusive |
| `bandit` vs `fixed` | 60 | 1.041 | -4.1% | [0.963, 1.118] | 0.9510 | inconclusive |
| `thompson` vs `fixed` | 60 | 0.996 | +0.4% | [0.931, 1.060] | 1.0000 | inconclusive |
| `exp3` vs `fixed` | 60 | 1.049 | -4.9% | [0.980, 1.115] | 0.6540 | inconclusive |
| `dynamic_k` vs `fixed` | 60 | 0.971 | +2.9% | [0.945, 0.997] | 0.1830 | candidate better (nominal only; Holm p >= 0.05) |
| `frozen_context` vs `fixed` | 60 | 1.059 | -5.9% | [1.000, 1.109] | 0.2525 | inconclusive |

### Raw GPU board energy

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 60 | 0.873 | +12.7% | [0.805, 0.958] | 0.0245 | candidate better |
| `adaptive` vs `fixed` | 60 | 1.023 | -2.3% | [0.948, 1.092] | 1.0000 | inconclusive |
| `bandit` vs `fixed` | 60 | 1.039 | -3.9% | [0.962, 1.115] | 0.9945 | inconclusive |
| `thompson` vs `fixed` | 60 | 0.992 | +0.8% | [0.927, 1.054] | 1.0000 | inconclusive |
| `exp3` vs `fixed` | 60 | 1.049 | -4.9% | [0.981, 1.113] | 0.6740 | inconclusive |
| `dynamic_k` vs `fixed` | 60 | 0.971 | +2.9% | [0.948, 0.995] | 0.1110 | candidate better (nominal only; Holm p >= 0.05) |
| `frozen_context` vs `fixed` | 60 | 1.061 | -6.1% | [1.004, 1.109] | 0.1950 | candidate worse (nominal only; Holm p >= 0.05) |

### Dynamic energy, requests that hit the token cap excluded (H10)

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 54 | 0.990 | +1.0% | [0.939, 1.044] | 0.9790 | inconclusive |
| `adaptive` vs `fixed` | 53 | 0.941 | +5.9% | [0.899, 0.985] | 0.0480 | candidate better |
| `bandit` vs `fixed` | 53 | 0.960 | +4.0% | [0.926, 0.996] | 0.1425 | candidate better (nominal only; Holm p >= 0.05) |
| `thompson` vs `fixed` | 53 | 0.933 | +6.7% | [0.901, 0.970] | 0.0035 | candidate better |
| `exp3` vs `fixed` | 53 | 0.987 | +1.3% | [0.951, 1.027] | 0.9790 | inconclusive |
| `dynamic_k` vs `fixed` | 54 | 0.974 | +2.6% | [0.943, 1.004] | 0.2670 | inconclusive |
| `frozen_context` vs `fixed` | 53 | 1.036 | -3.6% | [1.003, 1.071] | 0.1425 | candidate worse (nominal only; Holm p >= 0.05) |

## Secondary: per-request differences (mean over prompts)

| Metric | Candidate vs baseline | Clusters | Mean diff | Saving | 95% CI | Max saving (1-sided 95%) | p | MDE | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| energy_j | `fixed` vs `ordinary` | 60 | +13.9469 | +12.5% | [+3.4797, +26.2206] | +21.6% | 0.0183 | 16.2798 | candidate better (significant) |
| energy_j | `adaptive` vs `ordinary` | 60 | +6.4414 | +5.8% | [-5.9198, +15.0314] | +12.8% | 0.2755 | 15.3449 | inconclusive (no difference detected; not shown equivalent) |
| energy_j | `adaptive` vs `fixed` | 60 | -7.5055 | -7.7% | [-20.2760, +1.9605] | +0.9% | 0.2211 | 16.2396 | inconclusive (no difference detected; not shown equivalent) |
| energy_j | `bandit` vs `fixed` | 60 | -9.2049 | -9.5% | [-21.5118, +0.0617] | -1.1% | 0.1056 | 15.6148 | inconclusive (no difference detected; not shown equivalent) |
| energy_j | `frozen_context` vs `fixed` | 60 | -11.4952 | -11.8% | [-21.3577, -4.6165] | -5.5% | 0.0002 | 12.3154 | candidate worse (significant) |
| energy_j_per_token | `fixed` vs `ordinary` | 60 | -0.0454 | -3.0% | [-0.1591, +0.0620] | +2.9% | 0.4250 | 0.1560 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `adaptive` vs `ordinary` | 60 | +0.0865 | +5.7% | [+0.0449, +0.1252] | +7.8% | 0.0001 | 0.0573 | candidate better (significant) |
| energy_j_per_token | `adaptive` vs `fixed` | 60 | +0.1319 | +8.4% | [+0.0483, +0.2231] | +13.0% | 0.0041 | 0.1244 | candidate better (significant) |
| energy_j_per_token | `bandit` vs `fixed` | 60 | +0.1010 | +6.4% | [+0.0174, +0.1946] | +11.2% | 0.0215 | 0.1246 | candidate better (significant) |
| energy_j_per_token | `frozen_context` vs `fixed` | 60 | -0.0612 | -3.9% | [-0.1236, +0.0202] | +0.3% | 0.0947 | 0.1034 | inconclusive (no difference detected; not shown equivalent) |
| latency_s | `fixed` vs `ordinary` | 60 | +0.1978 | +12.1% | [+0.0450, +0.3754] | +21.0% | 0.0210 | 0.2359 | candidate better (significant) |
| latency_s | `adaptive` vs `ordinary` | 60 | +0.0899 | +5.5% | [-0.0913, +0.2144] | +12.5% | 0.3143 | 0.2252 | inconclusive (no difference detected; not shown equivalent) |
| latency_s | `adaptive` vs `fixed` | 60 | -0.1079 | -7.5% | [-0.2947, +0.0306] | +1.0% | 0.2314 | 0.2375 | inconclusive (no difference detected; not shown equivalent) |
| latency_s | `bandit` vs `fixed` | 60 | -0.1323 | -9.2% | [-0.3129, +0.0026] | -0.9% | 0.1141 | 0.2288 | inconclusive (no difference detected; not shown equivalent) |
| latency_s | `frozen_context` vs `fixed` | 60 | -0.1739 | -12.1% | [-0.3206, -0.0739] | -5.9% | 0.0000 | 0.1812 | candidate worse (significant) |

## Host-power sensitivity (GPU board + P_host x latency, J/request)

| P_host (W) | Candidate vs baseline | Saving | 95% CI | Verdict |
|---:|---|---:|---|---|
| 0 | `fixed` vs `ordinary` | +12.5% | [+3.480, +26.221] | candidate better (significant) |
| 0 | `adaptive` vs `ordinary` | +5.8% | [-5.920, +15.031] | inconclusive (no difference detected; not shown equivalent) |
| 0 | `adaptive` vs `fixed` | -7.7% | [-20.276, +1.961] | inconclusive (no difference detected; not shown equivalent) |
| 0 | `bandit` vs `fixed` | -9.5% | [-21.512, +0.062] | inconclusive (no difference detected; not shown equivalent) |
| 0 | `frozen_context` vs `fixed` | -11.8% | [-21.358, -4.617] | candidate worse (significant) |
| 15 | `fixed` vs `ordinary` | +12.4% | [+4.155, +31.898] | candidate better (significant) |
| 15 | `adaptive` vs `ordinary` | +5.7% | [-7.318, +18.253] | inconclusive (no difference detected; not shown equivalent) |
| 15 | `adaptive` vs `fixed` | -7.7% | [-24.714, +2.450] | inconclusive (no difference detected; not shown equivalent) |
| 15 | `bandit` vs `fixed` | -9.4% | [-26.252, +0.155] | inconclusive (no difference detected; not shown equivalent) |
| 15 | `frozen_context` vs `fixed` | -11.9% | [-26.123, -5.746] | candidate worse (significant) |
| 30 | `fixed` vs `ordinary` | +12.4% | [+4.830, +37.519] | candidate better (significant) |
| 30 | `adaptive` vs `ordinary` | +5.7% | [-8.681, +21.469] | inconclusive (no difference detected; not shown equivalent) |
| 30 | `adaptive` vs `fixed` | -7.6% | [-29.068, +2.940] | inconclusive (no difference detected; not shown equivalent) |
| 30 | `bandit` vs `fixed` | -9.4% | [-30.954, +0.176] | inconclusive (no difference detected; not shown equivalent) |
| 30 | `frozen_context` vs `fixed` | -11.9% | [-30.923, -6.855] | candidate worse (significant) |
| 45 | `fixed` vs `ordinary` | +12.4% | [+5.506, +43.155] | candidate better (significant) |
| 45 | `adaptive` vs `ordinary` | +5.7% | [-10.005, +24.723] | inconclusive (no difference detected; not shown equivalent) |
| 45 | `adaptive` vs `fixed` | -7.6% | [-33.458, +3.418] | inconclusive (no difference detected; not shown equivalent) |
| 45 | `bandit` vs `fixed` | -9.3% | [-35.648, +0.192] | inconclusive (no difference detected; not shown equivalent) |
| 45 | `frozen_context` vs `fixed` | -11.9% | [-35.736, -8.041] | candidate worse (significant) |

## Per-dataset (J/request)

### gsm8k

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 30 | -1.3% | [-8.216, +7.480] | 0.7772 | inconclusive (no difference detected; not shown equivalent) |
| `adaptive` vs `ordinary` | 30 | +8.2% | [+4.778, +12.658] | 0.0000 | candidate better (significant) |
| `adaptive` vs `fixed` | 30 | +9.3% | [+4.213, +14.495] | 0.0016 | candidate better (significant) |
| `bandit` vs `fixed` | 30 | +5.7% | [+1.181, +10.191] | 0.0182 | candidate better (significant) |
| `frozen_context` vs `fixed` | 30 | +0.3% | [-3.271, +3.933] | 0.8648 | inconclusive (no difference detected; not shown equivalent) |

### humaneval

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 30 | +24.1% | [+11.341, +50.142] | 0.0025 | candidate better (significant) |
| `adaptive` vs `ordinary` | 30 | +3.8% | [-19.711, +21.214] | 0.8282 | inconclusive (no difference detected; not shown equivalent) |
| `adaptive` vs `fixed` | 30 | -26.7% | [-47.188, -7.239] | 0.0066 | candidate worse (significant) |
| `bandit` vs `fixed` | 30 | -26.3% | [-46.377, -6.847] | 0.0127 | candidate worse (significant) |
| `frozen_context` vs `fixed` | 30 | -25.3% | [-41.195, -10.863] | 0.0000 | candidate worse (significant) |

## Output lengths (ordinary decoding)

| Dataset | Requests | Median tokens | Min | Max | Finish reasons |
|---|---:|---:|---:|---:|---|
| gsm8k | 60 | 61.5 | 20 | 256 | {'stop/EOS': 58, 'token cap': 2} |
| humaneval | 60 | 52.0 | 8 | 256 | {'stop/EOS': 50, 'token cap': 10} |

## GPU temperature at request end

| Policy | Mean C | Min C | Max C |
|---|---:|---:|---:|
| adaptive | 77.3 | 75 | 78 |
| always_observe | 76.9 | 75 | 78 |
| bandit | 77.2 | 76 | 79 |
| dynamic_k | 77.1 | 75 | 78 |
| exp3 | 77.3 | 76 | 78 |
| fixed | 77.1 | 75 | 78 |
| fixed_d12_k3 | 77.2 | 76 | 78 |
| frozen_context | 77.1 | 75 | 78 |
| never_observe | 77.2 | 75 | 78 |
| ordinary | 77.2 | 76 | 78 |
| selected_observe | 76.8 | 76 | 78 |
| thompson | 77.3 | 76 | 78 |

CPU package energy measured: False

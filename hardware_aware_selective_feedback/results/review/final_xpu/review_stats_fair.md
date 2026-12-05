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
| `fixed` vs `ordinary` | 30 | 0.851 | +14.9% | [0.777, 0.951] | 0.0070 | candidate better |
| `adaptive` vs `fixed` | 30 | 1.041 | -4.1% | [0.960, 1.127] | 1.0000 | inconclusive |
| `bandit` vs `fixed` | 30 | 1.047 | -4.7% | [0.951, 1.132] | 1.0000 | inconclusive |
| `thompson` vs `fixed` | 30 | 1.079 | -7.9% | [0.971, 1.190] | 0.8150 | inconclusive |
| `exp3` vs `fixed` | 30 | 1.060 | -6.0% | [0.951, 1.164] | 1.0000 | inconclusive |
| `dynamic_k` vs `fixed` | 30 | 0.972 | +2.8% | [0.879, 1.067] | 1.0000 | inconclusive |
| `frozen_context` vs `fixed` | 30 | 1.116 | -11.6% | [1.022, 1.187] | 0.0990 | candidate worse (nominal only; Holm p >= 0.05) |
| `del` vs `fixed` | 30 | 1.153 | -15.3% | [1.077, 1.250] | 0.0000 | candidate worse |

### Raw GPU board energy

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 30 | 0.858 | +14.2% | [0.784, 0.956] | 0.0210 | candidate better |
| `adaptive` vs `fixed` | 30 | 1.039 | -3.9% | [0.959, 1.122] | 1.0000 | inconclusive |
| `bandit` vs `fixed` | 30 | 1.040 | -4.0% | [0.944, 1.119] | 1.0000 | inconclusive |
| `thompson` vs `fixed` | 30 | 1.074 | -7.4% | [0.969, 1.182] | 0.9150 | inconclusive |
| `exp3` vs `fixed` | 30 | 1.050 | -5.0% | [0.942, 1.151] | 1.0000 | inconclusive |
| `dynamic_k` vs `fixed` | 30 | 0.967 | +3.3% | [0.876, 1.060] | 1.0000 | inconclusive |
| `frozen_context` vs `fixed` | 30 | 1.110 | -11.0% | [1.017, 1.178] | 0.1290 | candidate worse (nominal only; Holm p >= 0.05) |
| `del` vs `fixed` | 30 | 1.131 | -13.1% | [1.063, 1.213] | 0.0000 | candidate worse |

### Dynamic energy, requests that hit the token cap excluded (H10)

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 26 | 0.908 | +9.2% | [0.838, 0.988] | 0.0925 | candidate better (nominal only; Holm p >= 0.05) |
| `adaptive` vs `fixed` | 26 | 1.127 | -12.7% | [1.051, 1.200] | 0.0030 | candidate worse |
| `bandit` vs `fixed` | 26 | 1.063 | -6.3% | [0.979, 1.141] | 0.6120 | inconclusive |
| `thompson` vs `fixed` | 26 | 1.075 | -7.5% | [0.976, 1.181] | 0.6120 | inconclusive |
| `exp3` vs `fixed` | 25 | 1.055 | -5.5% | [0.981, 1.139] | 0.6120 | inconclusive |
| `dynamic_k` vs `fixed` | 26 | 1.050 | -5.0% | [0.981, 1.126] | 0.6120 | inconclusive |
| `frozen_context` vs `fixed` | 26 | 1.133 | -13.3% | [1.063, 1.200] | 0.0000 | candidate worse |
| `del` vs `fixed` | 27 | 1.215 | -21.5% | [1.123, 1.313] | 0.0000 | candidate worse |

## Secondary: per-request differences (mean over prompts)

| Metric | Candidate vs baseline | Clusters | Mean diff | Saving | 95% CI | Max saving (1-sided 95%) | p | MDE | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| energy_j | `fixed` vs `ordinary` | 30 | +88.5247 | +30.0% | [+25.8562, +163.7336] | +50.5% | 0.0130 | 99.0439 | candidate better (significant) |
| energy_j | `adaptive` vs `ordinary` | 30 | +57.9263 | +19.6% | [-2.4922, +126.6316] | +37.8% | 0.0792 | 90.3436 | inconclusive (no difference detected; not shown equivalent) |
| energy_j | `adaptive` vs `fixed` | 30 | -30.5984 | -14.8% | [-82.4881, +14.5561] | +3.7% | 0.2543 | 69.3992 | inconclusive (no difference detected; not shown equivalent) |
| energy_j | `bandit` vs `fixed` | 30 | -31.3850 | -15.2% | [-97.4277, +18.0625] | +6.3% | 0.3383 | 82.5289 | inconclusive (no difference detected; not shown equivalent) |
| energy_j | `frozen_context` vs `fixed` | 30 | -47.1440 | -22.8% | [-105.7918, +1.4123] | -2.7% | 0.1041 | 77.7164 | inconclusive (no difference detected; not shown equivalent) |
| energy_j | `del` vs `fixed` | 30 | -29.4242 | -14.2% | [-64.1864, +4.6026] | -0.5% | 0.1063 | 49.3045 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `fixed` vs `ordinary` | 30 | +0.1668 | +5.4% | [-0.0781, +0.3766] | +10.9% | 0.1672 | 0.3266 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `adaptive` vs `ordinary` | 30 | -0.0042 | -0.1% | [-0.2835, +0.2791] | +7.0% | 0.9774 | 0.3992 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `adaptive` vs `fixed` | 30 | -0.1710 | -5.8% | [-0.3302, -0.0136] | -1.4% | 0.0465 | 0.2300 | candidate worse (significant) |
| energy_j_per_token | `bandit` vs `fixed` | 30 | -0.0361 | -1.2% | [-0.2102, +0.1317] | +3.4% | 0.6881 | 0.2479 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `frozen_context` vs `fixed` | 30 | -0.2919 | -9.9% | [-0.5147, -0.0795] | -4.2% | 0.0084 | 0.3098 | candidate worse (significant) |
| energy_j_per_token | `del` vs `fixed` | 30 | -0.4584 | -15.6% | [-0.6739, -0.2553] | -9.9% | 0.0001 | 0.2956 | candidate worse (significant) |
| latency_s | `fixed` vs `ordinary` | 30 | +5.3131 | +29.7% | [+1.5267, +9.8518] | +50.1% | 0.0137 | 5.9807 | candidate better (significant) |
| latency_s | `adaptive` vs `ordinary` | 30 | +3.4725 | +19.4% | [-0.1955, +7.6121] | +37.6% | 0.0825 | 5.4670 | inconclusive (no difference detected; not shown equivalent) |
| latency_s | `adaptive` vs `fixed` | 30 | -1.8406 | -14.7% | [-5.0012, +0.9091] | +4.0% | 0.2593 | 4.2387 | inconclusive (no difference detected; not shown equivalent) |
| latency_s | `bandit` vs `fixed` | 30 | -1.8571 | -14.8% | [-5.8735, +1.1496] | +6.7% | 0.3492 | 4.9957 | inconclusive (no difference detected; not shown equivalent) |
| latency_s | `frozen_context` vs `fixed` | 30 | -2.8250 | -22.5% | [-6.3825, +0.1161] | -2.4% | 0.1077 | 4.7055 | inconclusive (no difference detected; not shown equivalent) |
| latency_s | `del` vs `fixed` | 30 | -1.6525 | -13.2% | [-3.7626, +0.4290] | +0.3% | 0.1385 | 3.0105 | inconclusive (no difference detected; not shown equivalent) |

## Host-power sensitivity (GPU board + P_host x latency, J/request)

| P_host (W) | Candidate vs baseline | Saving | 95% CI | Verdict |
|---:|---|---:|---|---|
| 0 | `fixed` vs `ordinary` | +30.0% | [+25.856, +163.734] | candidate better (significant) |
| 0 | `adaptive` vs `ordinary` | +19.6% | [-2.492, +126.632] | inconclusive (no difference detected; not shown equivalent) |
| 0 | `adaptive` vs `fixed` | -14.8% | [-82.488, +14.556] | inconclusive (no difference detected; not shown equivalent) |
| 0 | `bandit` vs `fixed` | -15.2% | [-97.428, +18.063] | inconclusive (no difference detected; not shown equivalent) |
| 0 | `frozen_context` vs `fixed` | -22.8% | [-105.792, +1.412] | inconclusive (no difference detected; not shown equivalent) |
| 0 | `del` vs `fixed` | -14.2% | [-64.186, +4.603] | inconclusive (no difference detected; not shown equivalent) |
| 15 | `fixed` vs `ordinary` | +29.9% | [+48.770, +311.622] | candidate better (significant) |
| 15 | `adaptive` vs `ordinary` | +19.5% | [-5.301, +240.374] | inconclusive (no difference detected; not shown equivalent) |
| 15 | `adaptive` vs `fixed` | -14.7% | [-157.959, +28.277] | inconclusive (no difference detected; not shown equivalent) |
| 15 | `bandit` vs `fixed` | -15.0% | [-185.584, +35.081] | inconclusive (no difference detected; not shown equivalent) |
| 15 | `frozen_context` vs `fixed` | -22.7% | [-201.649, +3.070] | inconclusive (no difference detected; not shown equivalent) |
| 15 | `del` vs `fixed` | -13.7% | [-120.546, +11.097] | inconclusive (no difference detected; not shown equivalent) |
| 30 | `fixed` vs `ordinary` | +29.8% | [+71.646, +459.511] | candidate better (significant) |
| 30 | `adaptive` vs `ordinary` | +19.5% | [-8.362, +354.548] | inconclusive (no difference detected; not shown equivalent) |
| 30 | `adaptive` vs `fixed` | -14.7% | [-233.085, +41.803] | inconclusive (no difference detected; not shown equivalent) |
| 30 | `bandit` vs `fixed` | -14.9% | [-273.806, +52.305] | inconclusive (no difference detected; not shown equivalent) |
| 30 | `frozen_context` vs `fixed` | -22.6% | [-297.506, +4.993] | inconclusive (no difference detected; not shown equivalent) |
| 30 | `del` vs `fixed` | -13.5% | [-176.980, +17.759] | inconclusive (no difference detected; not shown equivalent) |
| 45 | `fixed` vs `ordinary` | +29.8% | [+94.485, +607.400] | candidate better (significant) |
| 45 | `adaptive` vs `ordinary` | +19.5% | [-11.422, +468.729] | inconclusive (no difference detected; not shown equivalent) |
| 45 | `adaptive` vs `fixed` | -14.7% | [-308.384, +55.238] | inconclusive (no difference detected; not shown equivalent) |
| 45 | `bandit` vs `fixed` | -14.9% | [-361.909, +69.716] | inconclusive (no difference detected; not shown equivalent) |
| 45 | `frozen_context` vs `fixed` | -22.6% | [-393.363, +6.615] | inconclusive (no difference detected; not shown equivalent) |
| 45 | `del` vs `fixed` | -13.4% | [-233.289, +23.956] | inconclusive (no difference detected; not shown equivalent) |

## Per-dataset (J/request)

### gsm8k

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 15 | +13.1% | [-24.547, +97.500] | 0.4192 | inconclusive (no difference detected; not shown equivalent) |
| `adaptive` vs `ordinary` | 15 | -12.8% | [-99.368, +44.099] | 0.4396 | inconclusive (no difference detected; not shown equivalent) |
| `adaptive` vs `fixed` | 15 | -29.9% | [-134.156, -5.094] | 0.0551 | inconclusive (no difference detected; not shown equivalent) |
| `bandit` vs `fixed` | 15 | -2.4% | [-39.012, +26.325] | 0.8280 | inconclusive (no difference detected; not shown equivalent) |
| `frozen_context` vs `fixed` | 15 | -39.1% | [-179.636, -0.510] | 0.1148 | inconclusive (no difference detected; not shown equivalent) |
| `del` vs `fixed` | 15 | -34.1% | [-117.156, -30.524] | 0.0026 | candidate worse (significant) |

### humaneval

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 15 | +41.3% | [+37.432, +268.032] | 0.0215 | candidate better (significant) |
| `adaptive` vs `ordinary` | 15 | +41.4% | [+69.915, +233.554] | 0.0011 | candidate better (significant) |
| `adaptive` vs `fixed` | 15 | +0.2% | [-74.043, +58.173] | 0.9841 | inconclusive (no difference detected; not shown equivalent) |
| `bandit` vs `fixed` | 15 | -27.9% | [-175.637, +34.470] | 0.3627 | inconclusive (no difference detected; not shown equivalent) |
| `frozen_context` vs `fixed` | 15 | -6.6% | [-61.818, +39.532] | 0.6218 | inconclusive (no difference detected; not shown equivalent) |
| `del` vs `fixed` | 15 | +5.5% | [-24.754, +58.685] | 0.7270 | inconclusive (no difference detected; not shown equivalent) |

## Output lengths (ordinary decoding)

| Dataset | Requests | Median tokens | Min | Max | Finish reasons |
|---|---:|---:|---:|---:|---|
| gsm8k | 15 | 65 | 40 | 219 | {'stop/EOS': 15} |
| humaneval | 15 | 91 | 5 | 256 | {'stop/EOS': 11, 'token cap': 4} |

CPU package energy measured: False

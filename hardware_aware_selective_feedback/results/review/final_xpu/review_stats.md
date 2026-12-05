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
| `fixed` vs `ordinary` | 30 | 0.866 | +13.4% | [0.779, 0.975] | 0.0750 | candidate better (nominal only; Holm p >= 0.05) |
| `adaptive` vs `fixed` | 30 | 1.114 | -11.4% | [0.995, 1.229] | 0.1250 | inconclusive |
| `bandit` vs `fixed` | 30 | 1.137 | -13.7% | [1.028, 1.238] | 0.0750 | candidate worse (nominal only; Holm p >= 0.05) |
| `thompson` vs `fixed` | 30 | 1.153 | -15.3% | [1.023, 1.283] | 0.0750 | candidate worse (nominal only; Holm p >= 0.05) |
| `exp3` vs `fixed` | 30 | 1.132 | -13.2% | [1.009, 1.254] | 0.0930 | candidate worse (nominal only; Holm p >= 0.05) |
| `dynamic_k` vs `fixed` | 30 | 0.967 | +3.3% | [0.880, 1.056] | 0.4565 | inconclusive |
| `frozen_context` vs `fixed` | 30 | 1.166 | -16.6% | [1.060, 1.260] | 0.0140 | candidate worse |
| `del` vs `fixed` | 30 | 1.151 | -15.1% | [1.068, 1.255] | 0.0000 | candidate worse |

### Raw GPU board energy

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 30 | 0.867 | +13.3% | [0.781, 0.975] | 0.0740 | candidate better (nominal only; Holm p >= 0.05) |
| `adaptive` vs `fixed` | 30 | 1.113 | -11.3% | [0.995, 1.226] | 0.1310 | inconclusive |
| `bandit` vs `fixed` | 30 | 1.136 | -13.6% | [1.027, 1.236] | 0.0720 | candidate worse (nominal only; Holm p >= 0.05) |
| `thompson` vs `fixed` | 30 | 1.151 | -15.1% | [1.022, 1.281] | 0.0725 | candidate worse (nominal only; Holm p >= 0.05) |
| `exp3` vs `fixed` | 30 | 1.128 | -12.8% | [1.007, 1.250] | 0.1080 | candidate worse (nominal only; Holm p >= 0.05) |
| `dynamic_k` vs `fixed` | 30 | 0.966 | +3.4% | [0.879, 1.056] | 0.4540 | inconclusive |
| `frozen_context` vs `fixed` | 30 | 1.165 | -16.5% | [1.061, 1.259] | 0.0140 | candidate worse |
| `del` vs `fixed` | 30 | 1.143 | -14.3% | [1.062, 1.241] | 0.0000 | candidate worse |

### Dynamic energy, requests that hit the token cap excluded (H10)

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 26 | 0.914 | +8.6% | [0.818, 1.018] | 0.4740 | inconclusive |
| `adaptive` vs `fixed` | 26 | 1.077 | -7.7% | [0.976, 1.200] | 0.5430 | inconclusive |
| `bandit` vs `fixed` | 26 | 1.097 | -9.7% | [0.989, 1.211] | 0.4450 | inconclusive |
| `thompson` vs `fixed` | 26 | 1.104 | -10.4% | [1.000, 1.217] | 0.2910 | candidate worse (nominal only; Holm p >= 0.05) |
| `exp3` vs `fixed` | 26 | 1.076 | -7.6% | [0.973, 1.195] | 0.5430 | inconclusive |
| `dynamic_k` vs `fixed` | 26 | 1.037 | -3.7% | [0.965, 1.123] | 0.5430 | inconclusive |
| `frozen_context` vs `fixed` | 26 | 1.194 | -19.4% | [1.095, 1.304] | 0.0000 | candidate worse |
| `del` vs `fixed` | 27 | 1.229 | -22.9% | [1.137, 1.323] | 0.0000 | candidate worse |

## Secondary: per-request differences (mean over prompts)

| Metric | Candidate vs baseline | Clusters | Mean diff | Saving | 95% CI | Max saving (1-sided 95%) | p | MDE | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| energy_j | `fixed` vs `ordinary` | 30 | +85.0515 | +29.2% | [+21.1247, +163.1916] | +49.8% | 0.0181 | 100.0635 | candidate better (significant) |
| energy_j | `adaptive` vs `ordinary` | 30 | +10.1438 | +3.5% | [-1.4015, +24.0096] | +7.2% | 0.1315 | 18.2587 | inconclusive (no difference detected; not shown equivalent) |
| energy_j | `adaptive` vs `fixed` | 30 | -74.9077 | -36.3% | [-142.9686, -16.8972] | -11.7% | 0.0218 | 90.1495 | candidate worse (significant) |
| energy_j | `bandit` vs `fixed` | 30 | -80.7880 | -39.1% | [-155.4182, -19.3768] | -13.0% | 0.0217 | 97.3309 | candidate worse (significant) |
| energy_j | `frozen_context` vs `fixed` | 30 | -59.7899 | -29.0% | [-120.3003, -9.8107] | -8.2% | 0.0351 | 80.1591 | candidate worse (significant) |
| energy_j | `del` vs `fixed` | 30 | -31.8326 | -15.4% | [-63.6046, -0.6458] | -2.8% | 0.0573 | 45.2004 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `fixed` vs `ordinary` | 30 | +0.1288 | +4.1% | [-0.1342, +0.3850] | +10.7% | 0.3473 | 0.3706 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `adaptive` vs `ordinary` | 30 | +0.0622 | +2.0% | [-0.0428, +0.1716] | +4.9% | 0.2686 | 0.1549 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `adaptive` vs `fixed` | 30 | -0.0666 | -2.2% | [-0.2970, +0.1808] | +4.5% | 0.5999 | 0.3371 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `bandit` vs `fixed` | 30 | -0.1328 | -4.4% | [-0.3613, +0.1163] | +2.6% | 0.3069 | 0.3490 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `frozen_context` vs `fixed` | 30 | -0.4540 | -15.2% | [-0.7003, -0.2173] | -8.7% | 0.0008 | 0.3483 | candidate worse (significant) |
| energy_j_per_token | `del` vs `fixed` | 30 | -0.5532 | -18.5% | [-0.9018, -0.2836] | -10.6% | 0.0001 | 0.4489 | candidate worse (significant) |
| latency_s | `fixed` vs `ordinary` | 30 | +5.1150 | +29.0% | [+1.2473, +9.8310] | +49.7% | 0.0190 | 6.0579 | candidate better (significant) |
| latency_s | `adaptive` vs `ordinary` | 30 | +0.6130 | +3.5% | [-0.0903, +1.4618] | +7.2% | 0.1395 | 1.1224 | inconclusive (no difference detected; not shown equivalent) |
| latency_s | `adaptive` vs `fixed` | 30 | -4.5019 | -35.9% | [-8.6258, -0.9976] | -11.3% | 0.0230 | 5.4670 | candidate worse (significant) |
| latency_s | `bandit` vs `fixed` | 30 | -4.8807 | -38.9% | [-9.4154, -1.1497] | -12.8% | 0.0221 | 5.9023 | candidate worse (significant) |
| latency_s | `frozen_context` vs `fixed` | 30 | -3.6210 | -28.9% | [-7.3075, -0.6050] | -8.0% | 0.0354 | 4.8647 | candidate worse (significant) |
| latency_s | `del` vs `fixed` | 30 | -1.7481 | -13.9% | [-3.6932, +0.1630] | -1.2% | 0.0868 | 2.7719 | inconclusive (no difference detected; not shown equivalent) |

## Host-power sensitivity (GPU board + P_host x latency, J/request)

| P_host (W) | Candidate vs baseline | Saving | 95% CI | Verdict |
|---:|---|---:|---|---|
| 0 | `fixed` vs `ordinary` | +29.2% | [+21.125, +163.192] | candidate better (significant) |
| 0 | `adaptive` vs `ordinary` | +3.5% | [-1.402, +24.010] | inconclusive (no difference detected; not shown equivalent) |
| 0 | `adaptive` vs `fixed` | -36.3% | [-142.969, -16.897] | candidate worse (significant) |
| 0 | `bandit` vs `fixed` | -39.1% | [-155.418, -19.377] | candidate worse (significant) |
| 0 | `frozen_context` vs `fixed` | -29.0% | [-120.300, -9.811] | candidate worse (significant) |
| 0 | `del` vs `fixed` | -15.4% | [-63.605, -0.646] | inconclusive (no difference detected; not shown equivalent) |
| 15 | `fixed` vs `ordinary` | +29.1% | [+39.834, +310.755] | candidate better (significant) |
| 15 | `adaptive` vs `ordinary` | +3.5% | [-2.748, +46.063] | inconclusive (no difference detected; not shown equivalent) |
| 15 | `adaptive` vs `fixed` | -36.1% | [-272.514, -31.820] | candidate worse (significant) |
| 15 | `bandit` vs `fixed` | -39.1% | [-296.406, -36.600] | candidate worse (significant) |
| 15 | `frozen_context` vs `fixed` | -28.9% | [-229.857, -19.056] | candidate worse (significant) |
| 15 | `del` vs `fixed` | -14.7% | [-119.056, +1.970] | inconclusive (no difference detected; not shown equivalent) |
| 30 | `fixed` vs `ordinary` | +29.1% | [+58.544, +458.471] | candidate better (significant) |
| 30 | `adaptive` vs `ordinary` | +3.5% | [-4.156, +68.048] | inconclusive (no difference detected; not shown equivalent) |
| 30 | `adaptive` vs `fixed` | -36.1% | [-401.850, -46.785] | candidate worse (significant) |
| 30 | `bandit` vs `fixed` | -39.0% | [-437.282, -53.916] | candidate worse (significant) |
| 30 | `frozen_context` vs `fixed` | -28.9% | [-339.464, -28.316] | candidate worse (significant) |
| 30 | `del` vs `fixed` | -14.5% | [-174.170, +4.515] | inconclusive (no difference detected; not shown equivalent) |
| 45 | `fixed` vs `ordinary` | +29.0% | [+77.254, +606.093] | candidate better (significant) |
| 45 | `adaptive` vs `ordinary` | +3.5% | [-5.511, +89.843] | inconclusive (no difference detected; not shown equivalent) |
| 45 | `adaptive` vs `fixed` | -36.0% | [-531.185, -61.749] | candidate worse (significant) |
| 45 | `bandit` vs `fixed` | -39.0% | [-578.467, -71.046] | candidate worse (significant) |
| 45 | `frozen_context` vs `fixed` | -28.9% | [-449.009, -37.482] | candidate worse (significant) |
| 45 | `del` vs `fixed` | -14.3% | [-229.435, +6.607] | inconclusive (no difference detected; not shown equivalent) |

## Per-dataset (J/request)

### gsm8k

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 15 | +9.4% | [-37.844, +90.895] | 0.5820 | inconclusive (no difference detected; not shown equivalent) |
| `adaptive` vs `ordinary` | 15 | -0.3% | [-10.440, +10.726] | 0.9175 | inconclusive (no difference detected; not shown equivalent) |
| `adaptive` vs `fixed` | 15 | -10.6% | [-92.916, +37.702] | 0.5876 | inconclusive (no difference detected; not shown equivalent) |
| `bandit` vs `fixed` | 15 | -15.0% | [-104.932, +31.841] | 0.4477 | inconclusive (no difference detected; not shown equivalent) |
| `frozen_context` vs `fixed` | 15 | -43.1% | [-194.338, -4.762] | 0.0839 | inconclusive (no difference detected; not shown equivalent) |
| `del` vs `fixed` | 15 | -32.5% | [-112.226, -30.729] | 0.0020 | candidate worse (significant) |

### humaneval

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 15 | +42.3% | [+43.918, +272.255] | 0.0142 | candidate better (significant) |
| `adaptive` vs `ordinary` | 15 | +6.0% | [+1.800, +45.021] | 0.0748 | inconclusive (no difference detected; not shown equivalent) |
| `adaptive` vs `fixed` | 15 | -63.1% | [-233.071, -35.392] | 0.0175 | candidate worse (significant) |
| `bandit` vs `fixed` | 15 | -64.3% | [-250.363, -29.076] | 0.0256 | candidate worse (significant) |
| `frozen_context` vs `fixed` | 15 | -14.2% | [-76.756, +20.985] | 0.2650 | inconclusive (no difference detected; not shown equivalent) |
| `del` vs `fixed` | 15 | +2.4% | [-28.337, +47.681] | 0.8575 | inconclusive (no difference detected; not shown equivalent) |

## Output lengths (ordinary decoding)

| Dataset | Requests | Median tokens | Min | Max | Finish reasons |
|---|---:|---:|---:|---:|---|
| gsm8k | 15 | 65 | 40 | 219 | {'stop/EOS': 15} |
| humaneval | 15 | 91 | 5 | 256 | {'stop/EOS': 11, 'token cap': 4} |

CPU package energy measured: False

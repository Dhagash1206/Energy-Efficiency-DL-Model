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
| `fixed` vs `ordinary` | 60 | 0.832 | +16.8% | [0.786, 0.888] | 0.0000 | candidate better |
| `adaptive` vs `fixed` | 60 | 1.057 | -5.7% | [1.007, 1.103] | 0.0750 | candidate worse (nominal only; Holm p >= 0.05) |
| `bandit` vs `fixed` | 60 | 1.078 | -7.8% | [1.029, 1.131] | 0.0025 | candidate worse |
| `thompson` vs `fixed` | 60 | 1.000 | -0.0% | [0.959, 1.045] | 0.9570 | inconclusive |
| `exp3` vs `fixed` | 60 | 1.107 | -10.7% | [1.064, 1.149] | 0.0000 | candidate worse |
| `dynamic_k` vs `fixed` | 60 | 1.029 | -2.9% | [1.002, 1.057] | 0.0770 | candidate worse (nominal only; Holm p >= 0.05) |
| `frozen_context` vs `fixed` | 60 | 1.170 | -17.0% | [1.140, 1.204] | 0.0000 | candidate worse |
| `del` vs `fixed` | 60 | 1.127 | -12.7% | [1.061, 1.191] | 0.0040 | candidate worse |

### Raw GPU board energy

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 60 | 0.821 | +17.9% | [0.774, 0.879] | 0.0000 | candidate better |
| `adaptive` vs `fixed` | 60 | 1.068 | -6.8% | [1.020, 1.114] | 0.0180 | candidate worse |
| `bandit` vs `fixed` | 60 | 1.086 | -8.6% | [1.038, 1.140] | 0.0000 | candidate worse |
| `thompson` vs `fixed` | 60 | 1.006 | -0.6% | [0.965, 1.050] | 0.8710 | inconclusive |
| `exp3` vs `fixed` | 60 | 1.115 | -11.5% | [1.071, 1.157] | 0.0000 | candidate worse |
| `dynamic_k` vs `fixed` | 60 | 1.037 | -3.7% | [1.012, 1.064] | 0.0180 | candidate worse |
| `frozen_context` vs `fixed` | 60 | 1.173 | -17.3% | [1.146, 1.202] | 0.0000 | candidate worse |
| `del` vs `fixed` | 60 | 1.117 | -11.7% | [1.055, 1.180] | 0.0040 | candidate worse |

### Dynamic energy, requests that hit the token cap excluded (H10)

| Candidate vs baseline | Prompts | Ratio | Saving | 95% CI | p (Holm) | Verdict |
|---|---:|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 53 | 0.898 | +10.2% | [0.860, 0.937] | 0.0000 | candidate better |
| `adaptive` vs `fixed` | 54 | 1.000 | +0.0% | [0.963, 1.036] | 0.9665 | inconclusive |
| `bandit` vs `fixed` | 54 | 1.035 | -3.5% | [1.000, 1.072] | 0.1030 | inconclusive |
| `thompson` vs `fixed` | 54 | 0.954 | +4.6% | [0.925, 0.982] | 0.0045 | candidate better |
| `exp3` vs `fixed` | 54 | 1.061 | -6.1% | [1.025, 1.097] | 0.0000 | candidate worse |
| `dynamic_k` vs `fixed` | 54 | 1.049 | -4.9% | [1.020, 1.077] | 0.0020 | candidate worse |
| `frozen_context` vs `fixed` | 54 | 1.166 | -16.6% | [1.126, 1.205] | 0.0000 | candidate worse |
| `del` vs `fixed` | 53 | 1.194 | -19.4% | [1.152, 1.238] | 0.0000 | candidate worse |

## Secondary: per-request differences (mean over prompts)

| Metric | Candidate vs baseline | Clusters | Mean diff | Saving | 95% CI | Max saving (1-sided 95%) | p | MDE | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| energy_j | `fixed` vs `ordinary` | 60 | +21.9612 | +22.2% | [+11.7332, +35.0309] | +33.1% | 0.0000 | 16.6454 | candidate better (significant) |
| energy_j | `adaptive` vs `ordinary` | 60 | +16.6641 | +16.9% | [+9.2476, +27.8492] | +26.2% | 0.0000 | 13.9646 | candidate better (significant) |
| energy_j | `adaptive` vs `fixed` | 60 | -5.2971 | -6.9% | [-9.8486, -1.3208] | -2.6% | 0.0149 | 6.0714 | candidate worse (significant) |
| energy_j | `bandit` vs `fixed` | 60 | -6.6387 | -8.6% | [-11.5670, -2.6048] | -4.1% | 0.0008 | 6.5335 | candidate worse (significant) |
| energy_j | `frozen_context` vs `fixed` | 60 | -13.3440 | -17.4% | [-16.4722, -10.2825] | -14.1% | 0.0000 | 4.3678 | candidate worse (significant) |
| energy_j | `del` vs `fixed` | 60 | -13.7017 | -17.9% | [-20.5070, -8.5653] | -12.0% | 0.0000 | 8.7003 | candidate worse (significant) |
| energy_j_per_token | `fixed` vs `ordinary` | 60 | +0.0871 | +6.6% | [+0.0123, +0.1550] | +11.0% | 0.0190 | 0.1016 | candidate better (significant) |
| energy_j_per_token | `adaptive` vs `ordinary` | 60 | +0.0997 | +7.6% | [+0.0605, +0.1348] | +10.0% | 0.0000 | 0.0536 | candidate better (significant) |
| energy_j_per_token | `adaptive` vs `fixed` | 60 | +0.0125 | +1.0% | [-0.0335, +0.0603] | +4.3% | 0.6121 | 0.0676 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `bandit` vs `fixed` | 60 | -0.0279 | -2.3% | [-0.0770, +0.0265] | +1.3% | 0.3033 | 0.0741 | inconclusive (no difference detected; not shown equivalent) |
| energy_j_per_token | `frozen_context` vs `fixed` | 60 | -0.2170 | -17.7% | [-0.2621, -0.1731] | -14.7% | 0.0000 | 0.0643 | candidate worse (significant) |
| energy_j_per_token | `del` vs `fixed` | 60 | -0.1684 | -13.8% | [-0.2287, -0.1008] | -9.2% | 0.0000 | 0.0912 | candidate worse (significant) |
| latency_s | `fixed` vs `ordinary` | 60 | +0.4147 | +24.0% | [+0.2270, +0.6549] | +35.2% | 0.0000 | 0.3072 | candidate better (significant) |
| latency_s | `adaptive` vs `ordinary` | 60 | +0.2975 | +17.2% | [+0.1656, +0.5012] | +26.7% | 0.0000 | 0.2496 | candidate better (significant) |
| latency_s | `adaptive` vs `fixed` | 60 | -0.1172 | -8.9% | [-0.2040, -0.0430] | -4.1% | 0.0035 | 0.1158 | candidate worse (significant) |
| latency_s | `bandit` vs `fixed` | 60 | -0.1324 | -10.1% | [-0.2251, -0.0546] | -5.0% | 0.0002 | 0.1236 | candidate worse (significant) |
| latency_s | `frozen_context` vs `fixed` | 60 | -0.2345 | -17.9% | [-0.2932, -0.1819] | -14.5% | 0.0000 | 0.0789 | candidate worse (significant) |
| latency_s | `del` vs `fixed` | 60 | -0.2118 | -16.1% | [-0.3315, -0.1219] | -10.1% | 0.0000 | 0.1536 | candidate worse (significant) |
| cpu_plus_gpu_j | `fixed` vs `ordinary` | 60 | +31.1003 | +23.1% | [+16.8769, +49.0249] | +34.0% | 0.0000 | 23.0312 | candidate better (significant) |
| cpu_plus_gpu_j | `adaptive` vs `ordinary` | 60 | +22.9556 | +17.0% | [+12.9761, +38.0854] | +26.4% | 0.0000 | 19.0553 | candidate better (significant) |
| cpu_plus_gpu_j | `adaptive` vs `fixed` | 60 | -8.1448 | -7.9% | [-14.6825, -2.4940] | -3.3% | 0.0082 | 8.6338 | candidate worse (significant) |
| cpu_plus_gpu_j | `bandit` vs `fixed` | 60 | -9.5149 | -9.2% | [-16.3193, -3.8909] | -4.4% | 0.0005 | 9.0612 | candidate worse (significant) |
| cpu_plus_gpu_j | `frozen_context` vs `fixed` | 60 | -18.5193 | -17.9% | [-22.9119, -14.4174] | -14.5% | 0.0000 | 6.0634 | candidate worse (significant) |
| cpu_plus_gpu_j | `del` vs `fixed` | 60 | -17.6862 | -17.1% | [-26.8632, -10.7689] | -11.2% | 0.0000 | 11.8111 | candidate worse (significant) |

## Host-power sensitivity (GPU board + P_host x latency, J/request)

| P_host (W) | Candidate vs baseline | Saving | 95% CI | Verdict |
|---:|---|---:|---|---|
| 0 | `fixed` vs `ordinary` | +22.2% | [+11.733, +35.031] | candidate better (significant) |
| 0 | `adaptive` vs `ordinary` | +16.9% | [+9.248, +27.849] | candidate better (significant) |
| 0 | `adaptive` vs `fixed` | -6.9% | [-9.849, -1.321] | candidate worse (significant) |
| 0 | `bandit` vs `fixed` | -8.6% | [-11.567, -2.605] | candidate worse (significant) |
| 0 | `frozen_context` vs `fixed` | -17.4% | [-16.472, -10.282] | candidate worse (significant) |
| 0 | `del` vs `fixed` | -17.9% | [-20.507, -8.565] | candidate worse (significant) |
| 15 | `fixed` vs `ordinary` | +22.6% | [+15.134, +44.826] | candidate better (significant) |
| 15 | `adaptive` vs `ordinary` | +17.0% | [+11.777, +35.291] | candidate better (significant) |
| 15 | `adaptive` vs `fixed` | -7.3% | [-12.890, -1.957] | candidate worse (significant) |
| 15 | `bandit` vs `fixed` | -8.9% | [-14.916, -3.478] | candidate worse (significant) |
| 15 | `frozen_context` vs `fixed` | -17.5% | [-20.868, -13.102] | candidate worse (significant) |
| 15 | `del` vs `fixed` | -17.5% | [-25.471, -10.468] | candidate worse (significant) |
| 30 | `fixed` vs `ordinary` | +22.9% | [+18.524, +54.620] | candidate better (significant) |
| 30 | `adaptive` vs `ordinary` | +17.0% | [+14.247, +42.795] | candidate better (significant) |
| 30 | `adaptive` vs `fixed` | -7.6% | [-15.949, -2.671] | candidate worse (significant) |
| 30 | `bandit` vs `fixed` | -9.1% | [-18.310, -4.300] | candidate worse (significant) |
| 30 | `frozen_context` vs `fixed` | -17.5% | [-25.252, -15.829] | candidate worse (significant) |
| 30 | `del` vs `fixed` | -17.3% | [-30.438, -12.360] | candidate worse (significant) |
| 45 | `fixed` vs `ordinary` | +23.0% | [+21.929, +64.415] | candidate better (significant) |
| 45 | `adaptive` vs `ordinary` | +17.0% | [+16.750, +50.238] | candidate better (significant) |
| 45 | `adaptive` vs `fixed` | -7.8% | [-18.958, -3.337] | candidate worse (significant) |
| 45 | `bandit` vs `fixed` | -9.3% | [-21.718, -5.122] | candidate worse (significant) |
| 45 | `frozen_context` vs `fixed` | -17.6% | [-29.621, -18.575] | candidate worse (significant) |
| 45 | `del` vs `fixed` | -17.1% | [-35.364, -14.198] | candidate worse (significant) |

## Per-dataset (J/request)

### gsm8k

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 30 | +11.1% | [+4.927, +15.845] | 0.0001 | candidate better (significant) |
| `adaptive` vs `ordinary` | 30 | +11.3% | [+6.682, +13.950] | 0.0000 | candidate better (significant) |
| `adaptive` vs `fixed` | 30 | +0.3% | [-2.780, +2.985] | 0.8970 | inconclusive (no difference detected; not shown equivalent) |
| `bandit` vs `fixed` | 30 | -2.3% | [-4.071, +0.408] | 0.1354 | inconclusive (no difference detected; not shown equivalent) |
| `frozen_context` vs `fixed` | 30 | -14.2% | [-13.623, -8.806] | 0.0000 | candidate worse (significant) |
| `del` vs `fixed` | 30 | -18.6% | [-18.601, -10.705] | 0.0000 | candidate worse (significant) |

### humaneval

| Candidate vs baseline | Clusters | Saving | 95% CI | p | Verdict |
|---|---:|---:|---|---:|---|
| `fixed` vs `ordinary` | 30 | +31.3% | [+14.690, +57.945] | 0.0001 | candidate better (significant) |
| `adaptive` vs `ordinary` | 30 | +21.4% | [+9.003, +45.134] | 0.0000 | candidate better (significant) |
| `adaptive` vs `fixed` | 30 | -14.4% | [-18.635, -3.752] | 0.0059 | candidate worse (significant) |
| `bandit` vs `fixed` | 30 | -15.4% | [-20.843, -3.992] | 0.0033 | candidate worse (significant) |
| `frozen_context` vs `fixed` | 30 | -20.7% | [-20.972, -10.107] | 0.0000 | candidate worse (significant) |
| `del` vs `fixed` | 30 | -17.0% | [-26.006, -3.463] | 0.0068 | candidate worse (significant) |

## Output lengths (ordinary decoding)

| Dataset | Requests | Median tokens | Min | Max | Finish reasons |
|---|---:|---:|---:|---:|---|
| gsm8k | 60 | 61.5 | 20 | 256 | {'stop/EOS': 58, 'token cap': 2} |
| humaneval | 60 | 56.5 | 8 | 256 | {'stop/EOS': 48, 'token cap': 12} |

## GPU temperature at request end

| Policy | Mean C | Min C | Max C |
|---|---:|---:|---:|
| adaptive | 86.0 | 81 | 88 |
| always_observe | 86.4 | 85 | 88 |
| bandit | 86.2 | 83 | 91 |
| del | 86.2 | 83 | 88 |
| dynamic_k | 86.3 | 80 | 89 |
| exp3 | 86.1 | 81 | 90 |
| fixed | 86.2 | 81 | 88 |
| fixed_d12_k3 | 86.2 | 83 | 87 |
| frozen_context | 86.4 | 85 | 89 |
| never_observe | 86.2 | 82 | 88 |
| ordinary | 86.2 | 83 | 89 |
| selected_observe | 86.4 | 82 | 88 |
| thompson | 85.9 | 81 | 90 |

CPU package energy measured: True

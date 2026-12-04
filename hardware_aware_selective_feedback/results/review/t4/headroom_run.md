# LayerSkip selective-feedback experiment

Model: facebook/layerskip-llama3.2-1B at 81deb0f88734409cca506bcefcfb5c6bd2667565; fp16 on cuda:0.
Objective: energy. Energy boundary: nvidia_gpu.
Counter: NVML cumulative GPU energy counter (mJ).
Observer pairs: 3 across 3 calibration prompts.
Best executed fixed setting varies across prompts: True.
Prompts: 16 calibration, 20 held out; 2 held-out repeat(s), 256 maximum generated tokens.
836/849 executed requests matched native greedy token IDs. Excluded from adaptive/bandit selection after a mismatch: depth=4 length=3, depth=4 length=4, depth=8 length=3, depth=12 length=3, depth=12 length=4. Policies with mismatches are not valid exact-output comparisons.

Observer projection period: 1 verification cycle(s).

| Policy | Runs | Latency s/token | Total J/token | Static idle J/token | Dynamic excess J/token | Greedy mismatches |
|---|---:|---:|---:|---:|---:|---:|
| ordinary | 40 | 0.021956 | 1.497395 | not measured | not measured | 0 |
| fixed | 40 | 0.019679 | 1.337887 | not measured | not measured | 2 |
| fixed_d12_k3 | 40 | 0.021299 | 1.442743 | not measured | not measured | 2 |
| never_observe | 40 | 0.021149 | 1.440795 | not measured | not measured | 0 |
| selected_observe | 40 | 0.021987 | 1.483553 | not measured | not measured | 0 |
| always_observe | 40 | 0.022301 | 1.504630 | not measured | not measured | 0 |
| bandit | 40 | 0.019974 | 1.352649 | not measured | not measured | 0 |
| adaptive | 40 | 0.021970 | 1.495336 | not measured | not measured | 0 |
| arm_d4_k1 | 40 | 0.018999 | 1.297377 | not measured | not measured | 0 |
| arm_d4_k2 | 40 | 0.018526 | 1.260488 | not measured | not measured | 0 |
| arm_d4_k3 | 40 | 0.019664 | 1.333259 | not measured | not measured | 2 |
| arm_d4_k4 | 40 | 0.021000 | 1.418226 | not measured | not measured | 2 |
| arm_d8_k1 | 40 | 0.019980 | 1.365107 | not measured | not measured | 0 |
| arm_d8_k2 | 40 | 0.020224 | 1.375105 | not measured | not measured | 0 |
| arm_d8_k3 | 40 | 0.021159 | 1.439632 | not measured | not measured | 0 |
| arm_d8_k4 | 40 | 0.022725 | 1.542648 | not measured | not measured | 0 |
| arm_d12_k1 | 40 | 0.020931 | 1.425618 | not measured | not measured | 0 |
| arm_d12_k2 | 40 | 0.020937 | 1.435295 | not measured | not measured | 0 |
| arm_d12_k3 | 40 | 0.021332 | 1.447782 | not measured | not measured | 2 |
| arm_d12_k4 | 40 | 0.022065 | 1.497751 | not measured | not measured | 2 |

Observed feedback cost per request (selected/all): selected_observe 3.780500 J, always_observe 5.858500 J.
Observer overhead is measured by same-prompt paired executions. Raw runs, order, token IDs, valid feedback, and paired deltas are in headroom_run.json.
Calibration work is reported separately and is not allocated to any single baseline.
This is a correctness and feasibility run. Small samples and hardware measurement variability do not establish a speed or energy advantage, and there is no novelty claim.

Idle subtraction is a resident-model reference estimate, not a physical power decomposition.
Negative dynamic excess values are retained. Selection still optimizes total measured energy.

## Calibration-inclusive energy break-even

Stationary-workload projections, not measured lifetime savings. All shared calibration
and idle sampling is charged to adaptive; fixed baselines have zero calibration charge.
Model loading, greedy reference generation, and decisions outside Meter remain excluded.

| Baseline | Exact-output energy comparison | Break-even requests |
|---|---|---:|
| ordinary | valid | 31077 |
| fixed | greedy mismatch or inconsistent generated tokens | no supported crossing |
| never_observe | candidate mean request energy is not lower | no supported crossing |
| fixed_d12_k3 | greedy mismatch or inconsistent generated tokens | no supported crossing |

## Task quality (one greedy completion per task)

Timing repeats are not independent quality samples. Scores use repeat 0, including greedy mismatches.

| Policy | GSM8K accuracy | GSM8K tasks | HumanEval pass@1 | HumanEval tasks |
|---|---:|---:|---:|---:|
| arm_d4_k1 | 0.2000 | 10 | not executed | 10 |
| arm_d8_k2 | 0.2000 | 10 | not executed | 10 |
| always_observe | 0.2000 | 10 | not executed | 10 |
| fixed_d12_k3 | 0.2000 | 10 | not executed | 10 |
| bandit | 0.2000 | 10 | not executed | 10 |
| never_observe | 0.2000 | 10 | not executed | 10 |
| arm_d12_k2 | 0.2000 | 10 | not executed | 10 |
| ordinary | 0.2000 | 10 | not executed | 10 |
| arm_d12_k1 | 0.2000 | 10 | not executed | 10 |
| arm_d12_k3 | 0.2000 | 10 | not executed | 10 |
| adaptive | 0.2000 | 10 | not executed | 10 |
| arm_d12_k4 | 0.2000 | 10 | not executed | 10 |
| arm_d8_k1 | 0.2000 | 10 | not executed | 10 |
| arm_d8_k4 | 0.2000 | 10 | not executed | 10 |
| arm_d4_k3 | 0.2000 | 10 | not executed | 10 |
| arm_d4_k4 | 0.2000 | 10 | not executed | 10 |
| arm_d8_k3 | 0.2000 | 10 | not executed | 10 |
| selected_observe | 0.2000 | 10 | not executed | 10 |
| arm_d4_k2 | 0.2000 | 10 | not executed | 10 |
| fixed | 0.2000 | 10 | not executed | 10 |

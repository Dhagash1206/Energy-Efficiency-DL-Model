# LayerSkip selective-feedback experiment

Model: facebook/layerskip-llama3.2-1B at 81deb0f88734409cca506bcefcfb5c6bd2667565; fp16 on cuda:0.
Objective: energy. Energy boundary: nvidia_gpu.
Counter: NVML cumulative GPU energy counter (mJ).
Observer pairs: 8 across 8 calibration prompts.
Best executed fixed setting varies across prompts: True.
Prompts: 16 calibration, 60 held out; 2 held-out repeat(s), 256 maximum generated tokens.
1564/1659 executed requests matched native greedy token IDs. Excluded from adaptive/bandit selection after a mismatch: . Policies with mismatches are not valid exact-output comparisons.

Observer projection period: 1 verification cycle(s).

| Policy | Runs | Latency s/token | Total J/token | Static idle J/token | Dynamic excess J/token | Greedy mismatches |
|---|---:|---:|---:|---:|---:|---:|
| ordinary | 120 | 0.021939 | 1.254048 | 0.464515 | 0.789533 | 4 |
| fixed | 120 | 0.017598 | 1.029323 | 0.372615 | 0.656708 | 8 |
| fixed_d12_k3 | 120 | 0.021174 | 1.227574 | 0.448312 | 0.779262 | 6 |
| never_observe | 120 | 0.020731 | 1.200053 | 0.438934 | 0.761119 | 6 |
| selected_observe | 120 | 0.022876 | 1.361793 | 0.484364 | 0.877429 | 6 |
| always_observe | 120 | 0.023581 | 1.409085 | 0.499286 | 0.909798 | 6 |
| bandit | 120 | 0.019372 | 1.118229 | 0.410167 | 0.708062 | 8 |
| adaptive | 120 | 0.019153 | 1.099379 | 0.405538 | 0.693841 | 6 |
| frozen_context | 120 | 0.020725 | 1.207199 | 0.438809 | 0.768390 | 6 |
| del | 120 | 0.019377 | 1.150094 | 0.410275 | 0.739819 | 8 |
| thompson | 120 | 0.017873 | 1.035461 | 0.378425 | 0.657036 | 8 |
| exp3 | 120 | 0.019877 | 1.147953 | 0.420870 | 0.727083 | 9 |
| dynamic_k | 120 | 0.018523 | 1.067923 | 0.392189 | 0.675734 | 8 |

Observed feedback cost per request (selected/all): selected_observe 11.387500 J, always_observe 13.453250 J.
Observer overhead is measured by same-prompt paired executions. Raw runs, order, token IDs, valid feedback, and paired deltas are in p5_fair.json.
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
| ordinary | greedy mismatch or inconsistent generated tokens | no supported crossing |
| fixed | greedy mismatch or inconsistent generated tokens | no supported crossing |
| never_observe | greedy mismatch or inconsistent generated tokens | no supported crossing |
| fixed_d12_k3 | greedy mismatch or inconsistent generated tokens | no supported crossing |

## Task quality (one greedy completion per task)

Timing repeats are not independent quality samples. Scores use repeat 0, including greedy mismatches.

| Policy | GSM8K accuracy | GSM8K tasks | HumanEval pass@1 | HumanEval tasks |
|---|---:|---:|---:|---:|
| frozen_context | 0.1667 | 30 | not executed | 30 |
| del | 0.1667 | 30 | not executed | 30 |
| thompson | 0.1667 | 30 | not executed | 30 |
| dynamic_k | 0.1667 | 30 | not executed | 30 |
| bandit | 0.1667 | 30 | not executed | 30 |
| exp3 | 0.1667 | 30 | not executed | 30 |
| never_observe | 0.1667 | 30 | not executed | 30 |
| fixed | 0.1667 | 30 | not executed | 30 |
| always_observe | 0.1667 | 30 | not executed | 30 |
| adaptive | 0.1667 | 30 | not executed | 30 |
| fixed_d12_k3 | 0.1667 | 30 | not executed | 30 |
| selected_observe | 0.1667 | 30 | not executed | 30 |
| ordinary | 0.1667 | 30 | not executed | 30 |

## DEL comparison (independent greedy paper port)

This is a local implementation comparison, not a reproduction of published DEL speedups.
DEL's shadow projections and decisions are measured. Adaptive request-level decisions/updates
remain outside the generation meter; shared calibration is separate. These are not end-to-end savings.
Positive reduction means adaptive used less cost. No significance claim is made.

| Comparison | Exact-output valid | GPU energy reduction | Latency reduction |
|---|---|---:|---:|
| adaptive vs del | False | unavailable | unavailable |

Comparison invalid: greedy mismatch or inconsistent generated tokens.

| adaptive vs fixed_d12_k3 | False | unavailable | unavailable |

Comparison invalid: greedy mismatch or inconsistent generated tokens.


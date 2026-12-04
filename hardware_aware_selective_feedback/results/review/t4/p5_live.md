# LayerSkip selective-feedback experiment

Model: facebook/layerskip-llama3.2-1B at 81deb0f88734409cca506bcefcfb5c6bd2667565; fp16 on cuda:0.
Objective: energy. Energy boundary: nvidia_gpu.
Counter: NVML cumulative GPU energy counter (mJ).
Observer pairs: 8 across 8 calibration prompts.
Best executed fixed setting varies across prompts: True.
Prompts: 16 calibration, 60 held out; 2 held-out repeat(s), 256 maximum generated tokens.
1606/1659 executed requests matched native greedy token IDs. Excluded from adaptive/bandit selection after a mismatch: depth=4 length=1, depth=4 length=3, depth=4 length=4, depth=8 length=1, depth=8 length=3, depth=12 length=1, depth=12 length=3. Policies with mismatches are not valid exact-output comparisons.

Observer projection period: 1 verification cycle(s).

| Policy | Runs | Latency s/token | Total J/token | Static idle J/token | Dynamic excess J/token | Greedy mismatches |
|---|---:|---:|---:|---:|---:|---:|
| ordinary | 120 | 0.022241 | 1.514874 | 0.643757 | 0.871118 | 0 |
| fixed | 120 | 0.019512 | 1.322114 | 0.564770 | 0.757344 | 8 |
| fixed_d12_k3 | 120 | 0.021283 | 1.442363 | 0.616030 | 0.826333 | 4 |
| never_observe | 120 | 0.020746 | 1.410487 | 0.600494 | 0.809993 | 6 |
| selected_observe | 120 | 0.021533 | 1.451194 | 0.623265 | 0.827929 | 6 |
| always_observe | 120 | 0.021853 | 1.474678 | 0.632536 | 0.842142 | 6 |
| bandit | 120 | 0.022152 | 1.507452 | 0.641178 | 0.866274 | 1 |
| adaptive | 120 | 0.022243 | 1.514077 | 0.643810 | 0.870267 | 0 |
| frozen_context | 120 | 0.020775 | 1.407428 | 0.601306 | 0.806122 | 6 |
| del | 120 | 0.021278 | 1.435843 | 0.615879 | 0.819964 | 4 |
| thompson | 120 | 0.022264 | 1.520140 | 0.644405 | 0.875735 | 0 |
| exp3 | 120 | 0.022279 | 1.513868 | 0.644859 | 0.869009 | 0 |
| dynamic_k | 120 | 0.018978 | 1.290300 | 0.549299 | 0.741002 | 6 |

Observed feedback cost per request (selected/all): selected_observe 3.020250 J, always_observe 5.828500 J.
Observer overhead is measured by same-prompt paired executions. Raw runs, order, token IDs, valid feedback, and paired deltas are in p5_live.json.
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
| ordinary | valid | 240505 |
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


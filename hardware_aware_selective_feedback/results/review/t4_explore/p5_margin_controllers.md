# LayerSkip selective-feedback experiment

Model: facebook/layerskip-llama3.2-1B at 81deb0f88734409cca506bcefcfb5c6bd2667565; fp16 on cuda:0.
Objective: energy. Energy boundary: nvidia_gpu.
Counter: NVML cumulative GPU energy counter (mJ).
Observer pairs: 8 across 8 calibration prompts.
Best executed fixed setting varies across prompts: True.
Prompts: 16 calibration, 60 held out; 2 held-out repeat(s), 256 maximum generated tokens.
1594/1659 executed requests matched native greedy token IDs. Excluded from adaptive/bandit selection after a mismatch: . Policies with mismatches are not valid exact-output comparisons.

Observer projection period: 1 verification cycle(s).

| Policy | Runs | Latency s/token | Total J/token | Static idle J/token | Dynamic excess J/token | Greedy mismatches |
|---|---:|---:|---:|---:|---:|---:|
| ordinary | 120 | 0.021787 | 1.434028 | 0.610275 | 0.823754 | 0 |
| fixed | 120 | 0.019146 | 1.258716 | 0.536305 | 0.722410 | 8 |
| fixed_d12_k3 | 120 | 0.020856 | 1.377556 | 0.584207 | 0.793349 | 4 |
| never_observe | 120 | 0.020336 | 1.337117 | 0.569641 | 0.767476 | 6 |
| selected_observe | 120 | 0.021522 | 1.403167 | 0.602874 | 0.800293 | 6 |
| always_observe | 120 | 0.021996 | 1.440561 | 0.616146 | 0.824415 | 6 |
| bandit | 120 | 0.019817 | 1.307394 | 0.555101 | 0.752293 | 6 |
| adaptive | 120 | 0.021734 | 1.434665 | 0.608795 | 0.825869 | 0 |
| frozen_context | 120 | 0.020340 | 1.337596 | 0.569749 | 0.767847 | 6 |
| del | 120 | 0.021051 | 1.371665 | 0.589661 | 0.782004 | 4 |
| thompson | 120 | 0.018814 | 1.245081 | 0.527008 | 0.718073 | 3 |
| exp3 | 120 | 0.019976 | 1.319297 | 0.559559 | 0.759738 | 5 |
| dynamic_k | 120 | 0.018655 | 1.223391 | 0.522559 | 0.700833 | 6 |

Observed feedback cost per request (selected/all): selected_observe 5.730000 J, always_observe 6.521000 J.
Observer overhead is measured by same-prompt paired executions. Raw runs, order, token IDs, valid feedback, and paired deltas are in p5_margin_controllers.json.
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
| ordinary | candidate mean request energy is not lower | no supported crossing |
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


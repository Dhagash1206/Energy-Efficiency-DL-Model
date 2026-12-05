# LayerSkip selective-feedback experiment

Model: facebook/layerskip-llama3.2-1B at 81deb0f88734409cca506bcefcfb5c6bd2667565; fp16 on xpu:0.
Objective: energy. Energy boundary: cpu_packages.
Counter: Windows EMI CPU package cumulative energy (pWh).
Observer pairs: 8 across 8 calibration prompts.
Best executed fixed setting varies across prompts: True.
Prompts: 12 calibration, 30 held out; 1 held-out repeat(s), 256 maximum generated tokens.
323/473 executed requests matched native greedy token IDs. Excluded from adaptive/bandit selection after a mismatch: depth=8 length=1. Policies with mismatches are not valid exact-output comparisons.

Observer projection period: 1 verification cycle(s).

| Policy | Runs | Latency s/token | Total J/token | Static idle J/token | Dynamic excess J/token | Greedy mismatches |
|---|---:|---:|---:|---:|---:|---:|
| ordinary | 30 | 0.185448 | 3.062580 | 2.052545 | 1.010036 | 0 |
| fixed | 30 | 0.159634 | 2.626347 | 1.766839 | 0.859508 | 13 |
| fixed_d12_k3 | 30 | 0.185569 | 3.058278 | 2.053884 | 1.004394 | 9 |
| never_observe | 30 | 0.180407 | 2.967875 | 1.996755 | 0.971120 | 12 |
| selected_observe | 30 | 0.202788 | 3.365953 | 2.244467 | 1.121486 | 12 |
| always_observe | 30 | 0.214850 | 3.561523 | 2.377979 | 1.183544 | 12 |
| bandit | 30 | 0.165373 | 2.730298 | 1.830358 | 0.899940 | 8 |
| adaptive | 30 | 0.165563 | 2.727531 | 1.832459 | 0.895073 | 12 |
| frozen_context | 30 | 0.176679 | 2.914433 | 1.955493 | 0.958940 | 12 |
| del | 30 | 0.178897 | 2.971425 | 1.980045 | 0.991380 | 13 |
| thompson | 30 | 0.171041 | 2.820756 | 1.893090 | 0.927666 | 10 |
| exp3 | 30 | 0.166763 | 2.757218 | 1.845742 | 0.911476 | 5 |
| dynamic_k | 30 | 0.154043 | 2.540697 | 1.704953 | 0.835744 | 10 |

Observed feedback cost per request (selected/all): selected_observe 26.068746 J, always_observe 38.652010 J.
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
| frozen_context | 0.1333 | 15 | not executed | 15 |
| del | 0.2000 | 15 | not executed | 15 |
| thompson | 0.1333 | 15 | not executed | 15 |
| dynamic_k | 0.2000 | 15 | not executed | 15 |
| bandit | 0.2000 | 15 | not executed | 15 |
| exp3 | 0.2667 | 15 | not executed | 15 |
| never_observe | 0.1333 | 15 | not executed | 15 |
| fixed | 0.2000 | 15 | not executed | 15 |
| always_observe | 0.1333 | 15 | not executed | 15 |
| adaptive | 0.1333 | 15 | not executed | 15 |
| fixed_d12_k3 | 0.2000 | 15 | not executed | 15 |
| selected_observe | 0.1333 | 15 | not executed | 15 |
| ordinary | 0.2000 | 15 | not executed | 15 |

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


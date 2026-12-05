# LayerSkip selective-feedback experiment

Model: facebook/layerskip-llama3.2-1B at 81deb0f88734409cca506bcefcfb5c6bd2667565; fp16 on cuda:0.
Objective: energy. Energy boundary: nvidia_gpu.
Counter: NVML cumulative GPU energy counter (mJ).
Observer pairs: 8 across 8 calibration prompts.
Best executed fixed setting varies across prompts: True.
Prompts: 16 calibration, 60 held out; 2 held-out repeat(s), 256 maximum generated tokens.
1472/1539 executed requests matched native greedy token IDs. Excluded from adaptive/bandit selection after a mismatch: . Policies with mismatches are not valid exact-output comparisons.

Observer projection period: 1 verification cycle(s).

| Policy | Runs | Latency s/token | Total J/token | Static idle J/token | Dynamic excess J/token | Greedy mismatches |
|---|---:|---:|---:|---:|---:|---:|
| ordinary | 120 | 0.021982 | 1.495978 | 0.662141 | 0.833837 | 0 |
| fixed | 120 | 0.019277 | 1.305389 | 0.580668 | 0.724721 | 8 |
| fixed_d12_k3 | 120 | 0.021000 | 1.423976 | 0.632545 | 0.791431 | 4 |
| never_observe | 120 | 0.020536 | 1.389713 | 0.618585 | 0.771127 | 6 |
| selected_observe | 120 | 0.021401 | 1.439175 | 0.644635 | 0.794540 | 6 |
| always_observe | 120 | 0.021785 | 1.466399 | 0.656216 | 0.810183 | 6 |
| bandit | 120 | 0.019983 | 1.356345 | 0.601934 | 0.754410 | 6 |
| adaptive | 120 | 0.019682 | 1.335289 | 0.592854 | 0.742435 | 6 |
| frozen_context | 120 | 0.020505 | 1.384896 | 0.617639 | 0.767257 | 6 |
| thompson | 120 | 0.019029 | 1.295350 | 0.573193 | 0.722157 | 2 |
| exp3 | 120 | 0.020206 | 1.369136 | 0.608628 | 0.760508 | 5 |
| dynamic_k | 120 | 0.018728 | 1.267835 | 0.564122 | 0.703713 | 6 |

Observed feedback cost per request (selected/all): selected_observe 3.361750 J, always_observe 6.217500 J.
Observer overhead is measured by same-prompt paired executions. Raw runs, order, token IDs, valid feedback, and paired deltas are in p5_prior_controllers.json.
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
| exp3 | 0.1667 | 30 | not executed | 30 |
| fixed | 0.1667 | 30 | not executed | 30 |
| thompson | 0.1667 | 30 | not executed | 30 |
| never_observe | 0.1667 | 30 | not executed | 30 |
| dynamic_k | 0.1667 | 30 | not executed | 30 |
| bandit | 0.1667 | 30 | not executed | 30 |
| frozen_context | 0.1667 | 30 | not executed | 30 |
| always_observe | 0.1667 | 30 | not executed | 30 |
| adaptive | 0.1667 | 30 | not executed | 30 |
| fixed_d12_k3 | 0.1667 | 30 | not executed | 30 |
| selected_observe | 0.1667 | 30 | not executed | 30 |
| ordinary | 0.1667 | 30 | not executed | 30 |

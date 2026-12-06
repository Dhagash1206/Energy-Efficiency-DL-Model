# LayerSkip selective-feedback experiment

Model: facebook/layerskip-llama3.2-1B at 81deb0f88734409cca506bcefcfb5c6bd2667565; fp16 on cuda:0.
Objective: energy. Energy boundary: nvidia_gpu.
Counter: NVML cumulative GPU energy counter (mJ).
Observer pairs: 3 across 3 calibration prompts.
Best executed fixed setting varies across prompts: True.
Prompts: 16 calibration, 20 held out; 2 held-out repeat(s), 256 maximum generated tokens.
802/849 executed requests matched native greedy token IDs. Excluded from adaptive/bandit selection after a mismatch: depth=4 length=1, depth=4 length=2, depth=4 length=3, depth=4 length=4, depth=8 length=1, depth=8 length=2, depth=8 length=3, depth=8 length=4, depth=12 length=1, depth=12 length=2, depth=12 length=3, depth=12 length=4. Policies with mismatches are not valid exact-output comparisons.

Observer projection period: 1 verification cycle(s).

| Policy | Runs | Latency s/token | Total J/token | Static idle J/token | Dynamic excess J/token | Greedy mismatches |
|---|---:|---:|---:|---:|---:|---:|
| ordinary | 40 | 0.021922 | 1.176094 | not measured | not measured | 2 |
| fixed | 40 | 0.017727 | 0.979310 | not measured | not measured | 2 |
| fixed_d12_k3 | 40 | 0.021419 | 1.155700 | not measured | not measured | 2 |
| never_observe | 40 | 0.020898 | 1.142279 | not measured | not measured | 2 |
| selected_observe | 40 | 0.022968 | 1.284841 | not measured | not measured | 2 |
| always_observe | 40 | 0.023825 | 1.320508 | not measured | not measured | 2 |
| bandit | 40 | 0.021933 | 1.189564 | not measured | not measured | 2 |
| adaptive | 40 | 0.021494 | 1.150209 | not measured | not measured | 2 |
| arm_d4_k1 | 40 | 0.017591 | 0.971901 | not measured | not measured | 2 |
| arm_d4_k2 | 40 | 0.017643 | 0.968622 | not measured | not measured | 2 |
| arm_d4_k3 | 40 | 0.019035 | 1.051672 | not measured | not measured | 4 |
| arm_d4_k4 | 40 | 0.020574 | 1.138986 | not measured | not measured | 4 |
| arm_d8_k1 | 40 | 0.019211 | 1.048868 | not measured | not measured | 2 |
| arm_d8_k2 | 40 | 0.019684 | 1.081857 | not measured | not measured | 2 |
| arm_d8_k3 | 40 | 0.021015 | 1.139520 | not measured | not measured | 2 |
| arm_d8_k4 | 40 | 0.022502 | 1.211961 | not measured | not measured | 2 |
| arm_d12_k1 | 40 | 0.020565 | 1.124033 | not measured | not measured | 2 |
| arm_d12_k2 | 40 | 0.020770 | 1.124883 | not measured | not measured | 2 |
| arm_d12_k3 | 40 | 0.021422 | 1.172614 | not measured | not measured | 2 |
| arm_d12_k4 | 40 | 0.022236 | 1.200728 | not measured | not measured | 2 |

Observed feedback cost per request (selected/all): selected_observe 9.798000 J, always_observe 11.931500 J.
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
| ordinary | greedy mismatch or inconsistent generated tokens | no supported crossing |
| fixed | greedy mismatch or inconsistent generated tokens | no supported crossing |
| never_observe | greedy mismatch or inconsistent generated tokens | no supported crossing |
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

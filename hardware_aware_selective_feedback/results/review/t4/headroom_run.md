# LayerSkip selective-feedback experiment

Model: facebook/layerskip-llama3.2-1B at 81deb0f88734409cca506bcefcfb5c6bd2667565; fp16 on cuda:0.
Objective: energy. Energy boundary: nvidia_gpu.
Counter: NVML cumulative GPU energy counter (mJ).
Observer pairs: 3 across 3 calibration prompts.
Best executed fixed setting varies across prompts: True.
Prompts: 16 calibration, 20 held out; 2 held-out repeat(s), 256 maximum generated tokens.
581/849 executed requests matched native greedy token IDs. Excluded from adaptive/bandit selection after a mismatch: depth=4 length=1, depth=4 length=2, depth=4 length=3, depth=4 length=4, depth=8 length=1, depth=8 length=2, depth=8 length=3, depth=8 length=4, depth=12 length=1, depth=12 length=2, depth=12 length=3, depth=12 length=4. Policies with mismatches are not valid exact-output comparisons.

Observer projection period: 1 verification cycle(s).

| Policy | Runs | Latency s/token | Total J/token | Static idle J/token | Dynamic excess J/token | Greedy mismatches |
|---|---:|---:|---:|---:|---:|---:|
| ordinary | 40 | 0.021828 | 1.453771 | not measured | not measured | 0 |
| fixed | 40 | 0.021706 | 1.440209 | not measured | not measured | 0 |
| fixed_d12_k3 | 40 | 0.021139 | 1.399996 | not measured | not measured | 14 |
| never_observe | 40 | 0.020968 | 1.389712 | not measured | not measured | 16 |
| selected_observe | 40 | 0.022045 | 1.448339 | not measured | not measured | 16 |
| always_observe | 40 | 0.022480 | 1.487552 | not measured | not measured | 16 |
| bandit | 40 | 0.021807 | 1.432161 | not measured | not measured | 0 |
| adaptive | 40 | 0.021790 | 1.447804 | not measured | not measured | 0 |
| arm_d4_k1 | 40 | 0.018876 | 1.257838 | not measured | not measured | 4 |
| arm_d4_k2 | 40 | 0.018500 | 1.234182 | not measured | not measured | 18 |
| arm_d4_k3 | 40 | 0.019591 | 1.290319 | not measured | not measured | 22 |
| arm_d4_k4 | 40 | 0.020942 | 1.382657 | not measured | not measured | 20 |
| arm_d8_k1 | 40 | 0.019855 | 1.319088 | not measured | not measured | 14 |
| arm_d8_k2 | 40 | 0.020241 | 1.340185 | not measured | not measured | 18 |
| arm_d8_k3 | 40 | 0.021126 | 1.400820 | not measured | not measured | 16 |
| arm_d8_k4 | 40 | 0.022570 | 1.498268 | not measured | not measured | 20 |
| arm_d12_k1 | 40 | 0.020671 | 1.373909 | not measured | not measured | 8 |
| arm_d12_k2 | 40 | 0.020742 | 1.367796 | not measured | not measured | 12 |
| arm_d12_k3 | 40 | 0.021191 | 1.403606 | not measured | not measured | 14 |
| arm_d12_k4 | 40 | 0.022063 | 1.463667 | not measured | not measured | 22 |

Observed feedback cost per request (selected/all): selected_observe 4.896000 J, always_observe 6.399000 J.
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
| ordinary | valid | 10599 |
| fixed | candidate mean request energy is not lower | no supported crossing |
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

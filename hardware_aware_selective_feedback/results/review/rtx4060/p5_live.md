# LayerSkip selective-feedback experiment

Model: facebook/layerskip-llama3.2-1B at 81deb0f88734409cca506bcefcfb5c6bd2667565; fp16 on cuda:0.
Objective: energy. Energy boundary: nvidia_gpu.
Counter: NVML cumulative GPU energy counter (mJ).
Observer pairs: 8 across 8 calibration prompts.
Best executed fixed setting varies across prompts: True.
Prompts: 16 calibration, 60 held out; 2 held-out repeat(s), 256 maximum generated tokens.
1579/1659 executed requests matched native greedy token IDs. Excluded from adaptive/bandit selection after a mismatch: depth=4 length=1, depth=4 length=2, depth=4 length=3, depth=4 length=4, depth=8 length=1, depth=8 length=3, depth=12 length=1, depth=12 length=3. Policies with mismatches are not valid exact-output comparisons.

Observer projection period: 1 verification cycle(s).

| Policy | Runs | Latency s/token | Total J/token | Static idle J/token | Dynamic excess J/token | Greedy mismatches |
|---|---:|---:|---:|---:|---:|---:|
| ordinary | 120 | 0.022187 | 1.264249 | 0.396065 | 0.868184 | 4 |
| fixed | 120 | 0.017697 | 1.034883 | 0.315926 | 0.718957 | 8 |
| fixed_d12_k3 | 120 | 0.021354 | 1.224368 | 0.381206 | 0.843162 | 6 |
| never_observe | 120 | 0.020962 | 1.213803 | 0.374200 | 0.839603 | 6 |
| selected_observe | 120 | 0.022998 | 1.365531 | 0.410553 | 0.954978 | 6 |
| always_observe | 120 | 0.023884 | 1.415625 | 0.426362 | 0.989263 | 6 |
| bandit | 120 | 0.022143 | 1.265844 | 0.395281 | 0.870563 | 4 |
| adaptive | 120 | 0.022403 | 1.273939 | 0.399937 | 0.874002 | 4 |
| frozen_context | 120 | 0.020997 | 1.224152 | 0.374835 | 0.849318 | 6 |
| del | 120 | 0.019714 | 1.163271 | 0.351931 | 0.811341 | 8 |
| thompson | 120 | 0.022163 | 1.257051 | 0.395644 | 0.861407 | 4 |
| exp3 | 120 | 0.022259 | 1.262014 | 0.397353 | 0.864662 | 4 |
| dynamic_k | 120 | 0.018692 | 1.094292 | 0.333684 | 0.760608 | 8 |

Observed feedback cost per request (selected/all): selected_observe 10.605500 J, always_observe 11.239000 J.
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


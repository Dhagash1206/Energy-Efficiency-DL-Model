# LayerSkip selective-feedback experiment

Model: facebook/layerskip-llama3.2-1B at 81deb0f88734409cca506bcefcfb5c6bd2667565; fp16 on xpu:0.
Objective: energy. Energy boundary: cpu_packages.
Counter: Windows EMI CPU package cumulative energy (pWh).
Observer pairs: 8 across 8 calibration prompts.
Best executed fixed setting varies across prompts: True.
Prompts: 12 calibration, 30 held out; 1 held-out repeat(s), 256 maximum generated tokens.
370/473 executed requests matched native greedy token IDs. Excluded from adaptive/bandit selection after a mismatch: depth=4 length=1, depth=4 length=2, depth=4 length=3, depth=4 length=4, depth=8 length=1, depth=8 length=3, depth=12 length=1, depth=12 length=3. Policies with mismatches are not valid exact-output comparisons.

Observer projection period: 1 verification cycle(s).

| Policy | Runs | Latency s/token | Total J/token | Static idle J/token | Dynamic excess J/token | Greedy mismatches |
|---|---:|---:|---:|---:|---:|---:|
| ordinary | 30 | 0.183124 | 3.023973 | 1.076810 | 1.947162 | 0 |
| fixed | 30 | 0.159306 | 2.623204 | 0.936756 | 1.686447 | 13 |
| fixed_d12_k3 | 30 | 0.184272 | 3.029968 | 1.083559 | 1.946410 | 9 |
| never_observe | 30 | 0.180694 | 2.969787 | 1.062519 | 1.907267 | 12 |
| selected_observe | 30 | 0.206942 | 3.423976 | 1.216868 | 2.207108 | 12 |
| always_observe | 30 | 0.216950 | 3.593198 | 1.275716 | 2.317482 | 12 |
| bandit | 30 | 0.180693 | 2.979731 | 1.062516 | 1.917215 | 0 |
| adaptive | 30 | 0.176763 | 2.918710 | 1.039404 | 1.879306 | 0 |
| frozen_context | 30 | 0.185526 | 3.056837 | 1.090934 | 1.965903 | 12 |
| del | 30 | 0.179775 | 2.998631 | 1.057119 | 1.941512 | 13 |
| thompson | 30 | 0.182975 | 3.019779 | 1.075934 | 1.943845 | 0 |
| exp3 | 30 | 0.178810 | 2.960230 | 1.051441 | 1.908789 | 0 |
| dynamic_k | 30 | 0.153827 | 2.534896 | 0.904538 | 1.630358 | 10 |

Observed feedback cost per request (selected/all): selected_observe 34.186108 J, always_observe 38.423900 J.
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
| ordinary | valid | 2142 |
| fixed | greedy mismatch or inconsistent generated tokens | no supported crossing |
| never_observe | greedy mismatch or inconsistent generated tokens | no supported crossing |
| fixed_d12_k3 | greedy mismatch or inconsistent generated tokens | no supported crossing |

## Task quality (one greedy completion per task)

Timing repeats are not independent quality samples. Scores use repeat 0, including greedy mismatches.

| Policy | GSM8K accuracy | GSM8K tasks | HumanEval pass@1 | HumanEval tasks |
|---|---:|---:|---:|---:|
| frozen_context | 0.1333 | 15 | not executed | 15 |
| del | 0.2000 | 15 | not executed | 15 |
| thompson | 0.2000 | 15 | not executed | 15 |
| dynamic_k | 0.2000 | 15 | not executed | 15 |
| bandit | 0.2000 | 15 | not executed | 15 |
| exp3 | 0.2000 | 15 | not executed | 15 |
| never_observe | 0.1333 | 15 | not executed | 15 |
| fixed | 0.2000 | 15 | not executed | 15 |
| always_observe | 0.1333 | 15 | not executed | 15 |
| adaptive | 0.2000 | 15 | not executed | 15 |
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


# H1-CPU: why the zero-parameter cost model misses on the laptop CPU (time-boxed, Fri 5 Dec 2026)

Timing only (no energy), CPU fp32, LayerSkip Llama-3.2-1B, `.venv-cpu`, while the laptop was in
normal use. Scripts in the session scratchpad (`verify_cost.py`, `cycle_cost.py`, `head_n.py`,
`cpu_ops.py`, `cpu_pairs.py`); numbers below are what they printed.

| Test | Result | Verdict |
|---|---|---|
| Model fit on the CPU development sweep | MAE 0.168, Spearman 0.60; a constant +0.38 pass per cycle fits (MAE 0.022, post hoc) | model fails without a CPU term |
| Power: speculative vs ordinary | 0.998–1.007 on the CPU (also T4, iGPU) | energy follows time; not a power effect |
| H-a: multi-token verification is compute-bound | full pass over 2–5 new tokens = 0.97–1.16 of one token | **rejected** (would need ~1.4) |
| H-b: LM head repeated for k+1 positions | head on 4 positions = 1.47 × one position = +0.06 pass per cycle | **rejected** (too small) |
| Pieces of one d4_k3 cycle in isolation | 3 draft steps 1.00 pass (model 1.23); remainder 1.13 (model 1); cycle 2.14 (model 2.23) | kernels match the model |
| Operator profile inside `generate` | draft step 0.26 pass, remainder 0.95 pass; no copy/cat/mask hotspot | no software overhead found |
| One cProfile run inside `generate` | remainder 217 ms vs 145 ms ordinary step = 1.5 passes | the only run showing the excess |
| Time per ordinary pass across today's runs | 145–302 ms (2× range) | CPU clock/power state varies strongly |
| Alternating pairs, 6 calibration prompts, 64 tokens | ratio per prompt tracks the model within ±0.03 on 3 of 6; mean excess +0.08 (sweep: +0.17); sd 0.21 between prompts | excess is variable, not structural |

**Status: partly resolved.** The computation matches the cost model; the excess is variable between
prompts and runs and larger in long runs, which points at the CPU's dynamic clock/power state
(analogous to the T4's power cap), not at the decoding code. Not proven: CPU frequency is not
logged on Windows by the meter. Follow-up: tonight's CPU `base` stage records ms per layer pass for
ordinary and speculative decoding in the same session; if those agree with the model the gap is
attributed to frequency behaviour and reported as such, with the model's CPU validity stated as
"ranking and decision correct (regret 0.8 %), absolute ratio not".

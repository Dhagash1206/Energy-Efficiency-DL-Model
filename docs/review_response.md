# Review response plan: closing all six comments in 2–3 days

Branch: `review_fixes` (from `vinanth_patch5`, plus the measurement-window fix from `Dhagash_patch6`).

## 0. What the code audit found (read this first)

Three of the six comments come from real defects in the pipeline, not just presentation. They are fixed on this branch, so the new runs will produce numbers we can defend.

| # | Defect | Effect on the paper | Fix |
|---|---|---|---|
| A | `controller_study.py` read `experiment["observation_overhead"]`, but `run.py` writes `paired_observer_deltas`. The probe cost was silently 0. | The "hurdle = 0.0011 J" was just the two hard-coded constants (0.0001 + 0.001). That is the inconsistency in comment 3. | It now reads the paired deltas and estimates decision cost from the ledger. On the **existing** P5 data: probe 7.97 J, decision 0.17 J, hurdle **8.14 J**, adaptive − fixed = **+1.06 J/request**. That matches Table 3, and the conclusion is still REJECT PROBES. A regression test was added. |
| B | `run.py` never passed task stop strings to the decoders, so only EOS and `--tokens` could stop generation. P5 also used `--tokens 32`. | All 40 held-out requests hit exactly 32 tokens (comment 5). | `--task-stops`: GSM8K stops at `Question:` and HumanEval at a top-level `def/class/if/print/#` (lm-eval-harness conventions). These go through the committed-output contract for every decoder and for the greedy reference. |
| C | `configs/tiny_dev.json` has `fewshot_k: 0` and 2+2 test prompts. The paper says "pinned 5-shot". | Methods text does not match the run. | `configs/review_heldout.json` uses 5-shot GSM8K, 30 GSM8K + 30 HumanEval held-out, 8+8 calibration, and excludes exposed tasks. |
| D | With 4 prompt clusters, an exact permutation test **cannot give p < 0.125**, whatever the effect. The percentile bootstrap at n=4 gives intervals that are too narrow. | Even "fixed vs ordinary, p < 0.05" cannot be supported by the current held-out data (comment 1). | `review_analysis.py` adds an exact or Monte-Carlo sign-flip test, TOST equivalence, a one-sided bound and MDE. The main run will use 60 clusters × 2 repeats. |
| E | The NVML counter updates every few tens of ms. Each sub-second request was measured once, and the sweep ran configs in a fixed order with one number each. | Quantisation noise and thermal drift (comment 6). | The meter now repeats each deterministic request until a ≥1 s window has passed (ported from `Dhagash_patch6`). The sweep shuffles config order per prompt and repeat, and reports SD across 3 repeats. GPU temperature is logged per request. There is a cooldown between prompts and idle calibration. |
| F | `CostLedger` writes `overhead_energy_j = 0.0` for every request. | "Reconciled with exactly 0.0 J discrepancy" holds by construction, so it is not evidence. | Reword in the paper (see §3). The decision cost is now estimated separately in P6. |

Run the current numbers yourself, with no GPU needed:

```powershell
python -m hardware_aware_selective_feedback.controller_study --experiment-file hardware_aware_selective_feedback/results/publication/p5_live_experiment.json --output $env:TEMP\p6_fixed.json
```

```powershell
python -m hardware_aware_selective_feedback.review_analysis hardware_aware_selective_feedback/results/publication/p5_live_experiment.json --output $env:TEMP\review_p5.json
```

## 1. Point-by-point

### Comment 1: held-out set too small for "dominates"
- **Experiment:** 60 held-out prompts (30 GSM8K 5-shot + 30 HumanEval) × 2 repeats × 10 policies, about 1,200 measured test requests (was 40). Clusters = prompts.
- **Statistics:** prompt-clustered bootstrap (kept), plus an exact or MC sign-flip permutation test on cluster means. That test is valid at small n, and at n=60 it can resolve p well below 0.001. Per-dataset breakdowns are included.
- **Text:** drop "dominates". Write "a development-tuned fixed configuration was not outperformed by any adaptive controller we tested", with the effect size and CI.
- **Rebuttal sentence:** "We agree. The held-out set has been enlarged from 4 to 60 prompt clusters (2 repeats each). We also note that with 4 clusters an exact permutation test cannot reach p < 0.125, so the original significance claims have been withdrawn and replaced with the larger study's results."

### Comment 2: adaptive vs fixed is a null result
- **Statistics:** for adaptive vs fixed, report (i) the two-sided test, (ii) TOST equivalence at ±5% of fixed energy, and (iii) the **one-sided 95% upper bound on adaptive's saving**. Claim (iii) is the one we actually need: "adaptive saves at most U% relative to fixed". Also report the MDE, so readers can see what size of effect we could have detected.
- **Wording, chosen by outcome:**
  - TOST passes: "adaptive and fixed are equivalent within ±5% (TOST p = …)".
  - TOST fails but U is small: "no difference detected; any adaptive advantage is below U% (95% one-sided bound)".
  - Never write "adaptive fails".
- **Rebuttal:** "We have rephrased the result as an absence of evidence and added an equivalence test and an upper bound on the possible adaptive benefit."

### Comment 3: overhead numbers inconsistent
- **Cause:** defect A above. The 0.0011 J figure was a bug, not a measurement.
- **Text:** replace §4.3's bullet list with one table that uses the same units throughout (J/request):

  | Quantity | Value (current P5 data) | Source |
  |---|---:|---|
  | Selected-observer probe cost | 7.97 | median paired delta, observed vs. unobserved, same prompt |
  | All-observer probe cost | 8.54 | same |
  | Controller decision/update cost | 0.17 (estimate) | ledger time outside the meter × mean board power |
  | Hurdle (probe + decision + margin) | 8.14 | Eq. 4 |
  | Adaptive − fixed | +1.06 | paired, Table 3 |
  | Net expected gain over H=10 | −18.8 | → reject probes |

  Then restate Eq. 4 with H and the units explicit, and clarify that the adaptive selector itself **does not buy probes** at test time. The probe policies (`selected_observe`, `always_observe`) are separate rows.
- **Rebuttal:** "The reviewer is correct. The 0.0011 J figure came from a key-name bug that set the measured probe cost to zero. With the measured probe cost (7.97 J/request) and a ledger-based decision cost, the hurdle is 8.14 J/request. All quantities are now reported in J/request in one table. The conclusion is unchanged."

### Comment 4: one model, one GPU, two tasks
Pick what fits in the time available. Each option adds evidence, and the text should be narrowed whatever we manage.
- **Must do (text):** put scope in the title or abstract: "on a 4 GB laptop GPU with a 1B LayerSkip model". Move model, hardware and task scope from "Threats" into the abstract and conclusion. Remove the general "edge deployments" claim.
- **Cheap second hardware (about 2 h, can run in parallel):** run the same 1B pipeline on a free Kaggle/Colab **T4 (16 GB)**. NVML total-energy works on Turing. Linux also exposes RAPL there sometimes. Use the same command with `--device cuda` on Linux.
- **Bigger model (stretch, about 3 h on T4/P100):** use the same pipeline with `LAYERSKIP_MODEL=facebook/layerskip-llama2-7B` (needs HF access approval; FP16 ≈ 13.5 GB). Use `--repeats 1` and 20+20 prompts if time is short. The depth grid (4/8/12) is still valid for 32 layers. A sweep over {4, 8, 16} × {1, 2, 3} is better if time allows.
- **Optional (no cost):** this Core Ultra 7 laptop has an Intel Arc iGPU. With a PyTorch XPU build, `--device xpu` plus the EMI counter measures **SoC package energy** (CPU + iGPU), which gives a different hardware class and energy boundary.
- **Rebuttal:** "We have added [T4 / 7B] results and narrowed all claims to the evaluated setting."

### Comment 5: 0/2 accuracy and runs to max_tokens
- **Cause:** defect B (no task stops) and the 32-token cap.
- **Experiment:** `--task-stops --tokens 256 --task-quality`. Report the distribution of committed lengths and stop reasons per dataset (`review_analysis.py` prints this), and GSM8K accuracy and HumanEval pass@1 over 30 + 30 tasks. HumanEval scoring needs Docker running.
- **Text:** say plainly that the 1B base model is weak (published LayerSkip-1B scores are low on both tasks). Because speculative output is token-identical to greedy, **quality is identical across policies by construction**, and the energy comparison is per committed token over realistic answer lengths. Report J/request as the primary metric and J/token as secondary.
- **Rebuttal:** "The truncation was caused by missing task stop sequences in our harness, not by the model. With standard stop sequences, median output lengths are now [X] (GSM8K) and [Y] (HumanEval) tokens, [Z]% of requests end on a stop sequence, and accuracy is [..]."

### Comment 6: GPU-only energy, single-number sweep, no thermal or idle controls
- **CPU energy:** `--cpu-energy-source emi` reads the Windows EMI CPU-package counter over the same window as NVML. It worked without admin on our Core Ultra laptop; the runner script probes it on the 3050 laptop and falls back to GPU-only if it is unavailable. Report GPU, CPU and GPU+CPU.
- **Host sensitivity:** independent of the counter, `review_analysis.py` recomputes every comparison with P_host × latency for P_host ∈ {0, 15, 30, 45} W. Faster policies gain from this, so fixed-vs-ordinary savings shrink only slightly (current data: 20.3% → 17.8% at 45 W) and adaptive-vs-fixed does not change sign. This is the main defence if wall-plug power is not available.
- **Sweep:** 3 repeats, randomised config order per prompt and repeat, SD column. The winner is meaningful only if its gap to the runner-up exceeds the SD. Report it honestly: on the old data, `d4_k1` and `d4_k2` differ by 0.24%, which is a tie.
- **Thermal and idle:** 1 s measurement windows, idle calibration (5 × 2 s), a 5 s cooldown between prompts, per-request GPU temperature, and randomised policy order (already present). Report the temperature range per policy.
- **Wall-plug (optional):** if a ₹1,000 plug-in power meter is available, take one reading per policy over a 5-minute loop. One paragraph is enough.

## 2. Schedule (about 2.5 days)

| When | Who | Task |
|---|---|---|
| Day 1 morning | anyone | Check out `review_fixes`; `pip install -r requirements.txt` (run everything from the repo root). On the RTX 3050 laptop: `huggingface-cli login`, start Docker Desktop. |
| Day 1 midday | 3050 owner | `powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1 -Stage probe`, then `-Stage sweep` (about 35 min). |
| Day 1 afternoon → night | 3050 owner | `-Stage main` (about 1.5–2.5 h). Keep the laptop plugged in and untouched. |
| Day 1 parallel | second person | Kaggle/Colab T4: same sweep + main on Linux (comment 4); 7B if access is granted. |
| Day 2 morning | anyone | `-Stage analyze` on each result folder. Pool reports with `review_analysis.py a.json b.json`. |
| Day 2 | writers | Update tables 1–3, §4.3 and §4.5 and the abstract from `review_stats.md`, `p6_controller.md` and `p4_sweep.md`. Regenerate figures (`generate_paper_figures.py`). |
| Day 3 | all | Write the rebuttal letter (sentences above, filled in), cross-check every number against the JSON, freeze the bundle. |

Estimated GPU time on the 3050: sweep 16 prompts × 13 configs × 3 = 624 requests ≈ 35 min. Main run 60 × 2 × 10 policies ≈ 1,200 requests + references ≈ 1.5–2.5 h. If it takes too long, use `-Repeats 1`; that still gives 60 clusters.

## 3. Text changes to make in the paper regardless of the new numbers

1. **Title/abstract:** replace "dominates complex dynamic feedback controllers" with "was not outperformed by any adaptive controller we evaluated (95% upper bound on adaptive saving: U%)". Add the scope (1B model, RTX 3050 Laptop, GSM8K/HumanEval) to the abstract.
2. **Abstract and §6:** remove "p < 0.05" unless the 60-cluster run supports it. Report ΔE with its CI and permutation p.
3. **§3.1 Energy sensor:** "GPU board energy (NVML), and CPU-package energy (Windows EMI) where available; host-power sensitivity analysis for the remaining system draw."
4. **§3.3:** state the actual few-shot count used in the final run.
5. **§3.5:** "The ledger checks that per-request energy sums are consistent and that no sensor read was dropped. Decision and update overhead is timed outside the generation meter and converted to energy as an estimate (§4.3)." Remove "exactly 0.0 J discrepancy" as evidence.
6. **§4.1:** add the SD column. Call d4_k1 / d4_k2 a tie if their gap is less than SD. The frozen choice is still d4_k1 (chosen by rule before testing), and that is the honest statement.
7. **§4.3:** the unified J/request table above. Delete "0.0011 J".
8. **§4.4 break-even N\*=120:** recompute on the new data or drop it. It came from 4 prompts.
9. **§4.5:** replace the 4-task diagnostic with the 60-task length and stop-reason table and the accuracy numbers.
10. **§5.2 Threats:** keep it, but it no longer carries the scope argument alone.
11. **Contributions bullet "Empirical Rejection of Adaptive Superiority":** change to "No evidence of adaptive superiority".

## 4. Files changed on this branch

- `hardware_aware_selective_feedback/controller_study.py`: probe-cost bug fix, decision-cost estimate, per-request units; regression test in `tests/test_p6_controller.py`.
- `hardware_aware_selective_feedback/measurement.py`: repeated measurement window (from Dhagash_patch6), optional secondary CPU counter, GPU temperature.
- `hardware_aware_selective_feedback/run.py`: `--task-stops`, `--min-measure-seconds`, `--cpu-energy-source`, `--cooldown-seconds`; references use the same stop contract; `LAYERSKIP_MODEL` / `LAYERSKIP_REVISION` override.
- `hardware_aware_selective_feedback/baseline_selection.py`: randomised order, per-repeat spread, stops, measurement window.
- `hardware_aware_selective_feedback/review_analysis.py` (new): permutation test, TOST, MDE, host-power sensitivity, per-dataset, lengths, thermal.
- `configs/review_heldout.json`, `scripts/review_runs.ps1` (new).

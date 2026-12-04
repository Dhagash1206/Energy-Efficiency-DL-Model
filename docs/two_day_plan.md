# Two-day execution plan: Day 1 = Thu 4 Dec (today), Day 2 = Fri 5 Dec (final). Sat 6 Dec = buffer and submission only.

This is the plan to execute. `final_plan.md` explains the ideas and the prior-work check; `master_plan.md` maps the six review points. This file corrects the errors found in both (§1), fixes the device set (§2), gives an hour-level schedule with owners (§4), acceptance criteria (§5), a cut list (§7) and, in §9, **what the paper says for every possible outcome, including negative ones**, so no result can sink it.

---

## 1. Errors found in the earlier plans, and the correction

| # | Error | Correction |
|---|---|---|
| E1 | `master_plan.md` §4 says the RTX 3050 runs on "this laptop". **This laptop has no NVIDIA GPU** (Intel Core Ultra 7 155H, Intel Arc iGPU, 16 GB RAM). The 3050 is the teammate's. | All 3050 runs are done by the teammate (§4). This laptop runs the **CPU** and **Arc iGPU** studies, which become two more hardware classes at no extra cost. |
| E2 | The "six T4 mismatching configs" were read from `main`'s **calibration phase** log, not the sweep. Which configs the **sweep** filtered is unverified. | Phase 0 reads the per-request `greedy_match` in `p4_sweep.json` before anything is claimed. |
| E3 | The T4 frozen config was chosen under the strict exactness rule, and the plan proposes looser rules. Changing the rule after held-out data would break "do not change the frozen config after held-out results". | The **primary admission rule is fixed in `analysis_plan.md` before any held-out run** (the T4 `main` crashed before measuring, so no held-out T4 data exists). If the primary rule is not strict, the T4 baseline is re-frozen from the **development** sweep under that rule. Other rules are sensitivity analyses only. |
| E4 | The micro-calibration "disagreeing" with the sweep was read as an error. The calibration filters mismatches **per config on its own 6 prompts**; the sweep filters over 16 prompts. Both are correct under different data. | Score both under the same admission rule (Phase 0). |
| E5 | `final_plan.md` M1 asked for "≥ 4 devices" from teammates. Not realistic in 2 days. | Four hardware classes are available now: **RTX 3050 Laptop (teammate), Tesla T4 (Kaggle), Intel Arc iGPU (this laptop), Intel Core Ultra CPU (this laptop)**. |
| E6 | Logit margins at divergence points (needed for admission rule (b)) are **not logged**. | New script recomputes the reference top-2 margin at each first-divergence position with one FP32 forward pass over the reference prefix (CPU, this laptop). Rule (b) is defined on that FP32 margin. |
| E7 | `scripts/review_runs.ps1` hard-codes `--device cuda` and NVML. | Add a `-Device cuda|xpu|cpu` parameter. For xpu/cpu, the energy source becomes EMI package energy (on this chip the package includes the iGPU, so it is the right boundary for both). |
| E8 | The local Python environment (Python 3.13, torch 2.14 CPU, transformers 5.19) **cannot run the pipeline** (needs transformers 4.50.0). | Separate venv `.venv-xpu` with torch 2.6.0 XPU wheels + `requirements.txt`. Fallback if the XPU wheel fails: the CPU build of torch 2.6.0 (the CPU study still runs; the iGPU study is dropped and stated). |
| E9 | M3 (energy price of exactness) proposed a margin gate inside `engine.py` (~60 lines in the decoding hot path). Too risky for 2 days. | M3 is measured only as **FP16 vs FP32 on the T4** for the same configs and prompts (no engine change). The margin gate moves to future work. |
| E10 | HumanEval scoring was "3050 only (Docker)". | **This laptop has Docker 29.1.** Result rows store generated tokens, so all devices' outputs are scored here offline with `quality.py`, consistently. |
| E11 | Kaggle reruns need new code. Typing a base64 patch into the editor took ~1 h and is error-prone. | User uploads `kaggle_code.zip` once as a **private Kaggle dataset** (drag and drop, 1 min), or approves pushing `review_fixes`. The notebook then needs one short cell. |
| E12 | The title "Should Your GPU Speculate?" no longer fits with a CPU in the study. | "Should Your Hardware Speculate? Calibrate-then-Decide for Energy-Efficient Self-Speculative Decoding". |
| E13 | Pre-registration "before the final 3050 run" was the only confirmatory step. | Per-device protocol: **run the 90-s calibration → commit its predicted decision (hash in the paper) → run the sweep.** This gives four confirmatory tests of the method instead of one. |

---

## 2. Device matrix (what runs where)

| Device | Class | Energy boundary | Protocol | Owner |
|---|---|---|---|---|
| **RTX 3050 Laptop** | laptop dGPU | NVML GPU board + CPU package (EMI) + battery (boundary study) | Full: sweep ×3, micro, main 60 prompts ×2, headroom, boundary | teammate |
| **Tesla T4** (Kaggle) | datacentre GPU | NVML GPU board (host CPU not visible; stated) | Done: sweep, micro, headroom, quant. To run: main rerun, FP32 exactness, 7B INT8 (if access) | Claude via browser |
| **Intel Arc iGPU** (Core Ultra 7 155H) | integrated GPU | CPU package (includes iGPU) + battery | Reduced: micro, sweep 13 configs × 16 prompts × 2, main 30 prompts ×1 | this laptop |
| **Intel Core Ultra CPU** | CPU only | CPU package + battery | Reduced: micro, sweep 7 configs × 12 prompts × 1 (FP32/BF16), 128-token cap | this laptop |

Four hardware classes, three energy boundaries, one protocol. The CPU and iGPU rows make the "hardware decides" claim much harder to dismiss than two GPUs.

---

## 3. What is fixed in `analysis_plan.md` on Day 1, before any confirmatory run

1. **Primary metric:** dynamic energy per committed token (idle subtracted). **Secondary:** energy per request; latency.
2. **Primary admission rule:** (b) margin-explained. A mismatch is allowed only if the FP32 reference top-2 margin at the first divergence is < 0.5 logits; any other mismatch excludes the config. Sensitivity: (a) strict, (c) task-equivalent.
3. **Equivalence margin (TOST):** ±3 % J/token; α = 0.05; Holm correction over the primary family (fixed vs ordinary, each controller vs fixed, calibrate-then-decide vs sweep optimum).
4. **Selection stability threshold:** freeze a config only if it wins ≥ 60 % of 1,000 prompt bootstraps; otherwise freeze the cheaper of the tied configs and report the tie.
5. **Calibrate-then-decide rule:** micro design (6 configs × 6 prompts), five-parameter fit, abstain if the CI of the best speculative saving includes 0.
6. **Pre-registered predictions:** per device, the calibration's decision is committed before that device's sweep; for the 7B run, the decision from the T4-1B cost ratios scaled by model size is committed before the 7B sweep.
7. **Disclosure:** the T4 development sweep was seen before this plan was written.
8. **Hypotheses H1–H10 with the text for both outcomes** (§9), and the abstract template with slots.

---

## 4. Schedule (two working days; writing runs in parallel with the GPUs)

Principle: **GPUs never wait for writing, and writing never waits for GPUs.** Every section of the paper that does not depend on numbers is written on Day 1. Result sections are written on Day 2 from script-generated tables, using the outcome templates in §9.

### Day 1: Thursday 4 Dec (today)
| Time | Who | Task | Output |
|---|---|---|---|
| now | Claude | Check the Kaggle run; download `results_t4.zip` when done | T4 data |
| +0:30 | Claude | **Phase 0** (CPU): all-config J/token on the T4 sweep, mismatch table (config × prompt), selection stability, calibration vs sweep under the same rule | `t4_phase0.md` |
| +1:15 | Claude | Margin script (E6), run on the T4 mismatch prompts (FP32, CPU) | margins |
| +1:45 | Claude | `analysis_plan.md` (§3) with the outcome templates of §9; commit; record the hash | pre-registration |
| +2:00 | Claude | `review_runs.ps1 -Device` (E7); `.venv-xpu` (E8); `kaggle_code.zip`; `teammate.bundle` + `docs/teammate_runbook.md` | runnable everywhere |
| +2:30 | **you** | Upload `kaggle_code.zip` as a private Kaggle dataset (or approve a push); send bundle + runbook to the teammate | delivery |
| +2:45 | Claude | Kaggle **K2** (main rerun, ~2 h) and **K3** (FP32 exactness, ~45 min) as two versions | T4 confirmatory data |
| +3:00 → night | teammate | (laptop idle otherwise, sleep disabled) 3050: `probe` → `micro` → commit prediction → `sweep` (3 repeats) → `main` (60 × 2) → `headroom` | 3050 data by morning |
| ~22:00 → night | this laptop | **Only after all coding on this laptop is finished and every other program is closed** (the package counter measures the whole chip, so any other work corrupts the data): iGPU `micro` → commit prediction → `sweep`, then CPU `micro` → commit prediction → reduced `sweep`, chained in one script; plugged in, lid open, sleep disabled | iGPU + CPU data by morning |
| in parallel | team (writers) | Write sections that do not depend on results: introduction, related work (table from `final_plan.md` §2), method (cost model, calibrate-then-decide, abstain rule), measurement protocol, threats to validity (P1–P10), rebuttal-letter skeleton | ~60 % of the paper |
| in parallel | Claude (CPU) | Code: cross-device comparison, leave-one-device-out, calibrate-then-decide regret (sequential stopping, transfer prior), admission-rule report (M2), fastest-vs-greenest (M4), CO₂ table (M7), table generator that fills LaTeX/Markdown tables from JSON | analysis code ready |

### Day 2: Friday 5 Dec (final)
| Time | Who | Task |
|---|---|---|
| 08:00 | Claude | Collect overnight data; check every run's status file; rerun only what failed |
| 08:00–10:00 | Kaggle | **K4**: 7B INT8 reduced sweep if HF access arrived (prediction committed first); otherwise skip (cut list) |
| 08:00–09:30 | teammate | 3050 **unplugged** `boundary` (~1 h) |
| 08:30–10:00 | this laptop | iGPU reduced `main` (30 prompts) and battery boundary on the iGPU |
| 10:00–13:00 | Claude | All analyses on all devices; offline HumanEval scoring with Docker; figures; freeze `results/review/final/` |
| 13:00–17:00 | team | Results and discussion from generated tables, wording chosen by §9; abstract and conclusion last |
| 17:00–19:00 | Claude | **Number audit** (every number traced to JSON by script); rebuttal letter filled; consistency pass (terms, units, figure numbers) |
| 19:00–21:00 | team | Full read by every author; fix list |

### Saturday 6 Dec: buffer and submission only
Morning: apply the fix list; tag the commit; Zenodo archive; submit or send to the professor. No new experiments.

## 5. Review-point closure checklist (each needs a ✅ before submission)

| Point | Closed when | Evidence |
|---|---|---|
| 1. Tiny held-out set | ≥ 60 held-out prompts on the 3050, 60 on the T4, 30 on the iGPU; clustered CIs; MDE reported | `review_stats.md` per device |
| 2. Null adaptive result | TOST result or "inconclusive with MDE" stated; oracle ceiling shown; no "adaptive fails" anywhere in the text | `review_stats.md`, `headroom_*.md` |
| 3. Overhead mismatch | One reconciliation table (decision ≈ 0.001 J, probe ≈ 8 J, hurdle) with a ×0.5/×2 sensitivity | `p6_controller.md` |
| 4. One model / GPU / two tasks | 4 hardware classes; 7B if access (else stated); task-level results per dataset; CNN/DM only if time (cut list) | device matrix, per-dataset tables |
| 5. 0/2 accuracy, max_tokens | Accuracy with Wilson CIs on all held-out prompts; cap-hit share; conclusion checked per token, per request, and without capped runs | `review_stats.md` lengths section |
| 6. GPU-only energy, no repeats | CPU package + battery boundaries; idle subtraction; repeats with SD; temperature and clock drift test | boundary tables, sweep error bars |

---

## 6. Things the professor could still flag, and the pre-emptive answer

| Likely comment | Answer prepared |
|---|---|
| "The T4 result is a filter artifact." | Phase 0 + M2: winner reported under all three admission rules. |
| "The 1B model is too weak." | Length-matched metrics; 7B run or stated limitation; energy comparisons only between greedy-equivalent outputs. |
| "Kaggle hosts are shared and noisy." | Per-request idle subtraction, repeats, and drift test; T4 results compared within-run only. |
| "Calibration is just a cost model; what is new?" | Energy objective with abstain option, pre-registered on four hardware classes, regret including calibration energy, compared against online controllers (related-work table). |
| "Different protocols per device." | Device-protocol table; reduced protocols are stated and used only for the claims they support. |
| "Numbers do not match between sections." | Script-generated tables and the number audit. |

---

## 7. Cut list (drop in this order if behind, and say so in the paper)

1. CNN/DailyMail third task (state as limitation; per-dataset results cover task dependence).
2. 7B run (if HF access is not granted by 08:00 on Day 2).
3. Transfer prior for calibration (keep sequential stopping).
4. iGPU reduced `main` (keep the iGPU sweep + calibration, which is enough for M1 and N1).
5. Battery boundary on the 3050 (keep it on this laptop).

**Never cut:** Phase 0, `analysis_plan.md`, the T4 main rerun, the 3050 sweep + main, calibration on every device, and the number audit.

---

## 8. Risks for these two days

| Risk | Probability | Fallback |
|---|---|---|
| XPU wheel does not work on this Arc iGPU | medium | CPU-only study on this laptop; iGPU stated as future work |
| Teammate cannot start on Day 1 evening | medium | Day 2 from 08:00: sweep `-Repeats 2` + main `-Repeats 1` (~3.5 h, done by 12:00); headroom from the sweep (development oracle); boundary on this laptop only |
| Kaggle queue delays (1 h seen on Day 1) | high | Submit K2 and K3 on Day 1 afternoon; K4 goes first in the queue on Day 2 morning and is cut if not started by 10:00 |
| Phase 0 shows the T4 flip is an artifact | medium | Contribution 2 becomes "the apparent flip came from the exactness filter" (M2); M1 remains the centrepiece |
| CPU runs too slow | low | Drop to 8 prompts and 96 tokens; still enough for the calibration test |

---

## 9. Negative results: designed so that no outcome sinks the paper

### 9.1 The principle
The paper is framed as a **decision study with pre-registered hypotheses**: each hypothesis has its test, and the text for *both* outcomes is written into `analysis_plan.md` before the confirmatory runs (Day 1). Results then fill slots; they do not decide whether there is a paper. This also answers review point 2 directly: a null or negative result is reported as a measured finding with its precision, not as a failure.

### 9.2 What stands regardless of outcome
These contributions are valuable whatever the numbers say:
1. **Measurement protocol and artifact**: greedy-exact checks with stated admission rules, task stops, three energy boundaries, idle subtraction, repeats, selection stability, pre-registration; code + data with a DOI.
2. **Cross-hardware measurements on four hardware classes** with one protocol (laptop dGPU, datacentre GPU, iGPU, CPU). No prior energy study of self-speculation covers this range.
3. **Adaptation headroom** (whatever its size): a measured ceiling for any controller, with CIs.
4. **Controller comparison under complete accounting** (whatever the winner).
5. **Evaluation of calibrate-then-decide** (whether it works or not, with its regret and failure modes).

### 9.3 Outcome table (hypothesis → each outcome → what the paper says → what still stands)

| Hypothesis | If confirmed | If not confirmed (negative or null) | Paper still has |
|---|---|---|---|
| **H1** The energy-optimal configuration differs across hardware classes | "Hardware decides": the main result, explained by cost ratios | "One configuration is optimal on all four classes": a **portable default** (useful to practitioners), and the cost model explains why the ratios do not move the optimum | 9.2 (1–5) |
| **H2** Self-speculation saves energy on at least one device | Report the saving with CI per device | "Under full accounting, self-speculation of a 1B model saves no energy on any of four hardware classes." A clear negative result that contradicts speed-only papers, consistent with Dutta et al. (speed ≠ energy) | Calibrate-then-decide is then evaluated on **correct abstention** (it should choose ordinary decoding everywhere, at a fraction of the sweep's cost) |
| **H3** Calibrate-then-decide is within 2 % of the sweep optimum on ≥ 3 of 4 devices | Method contribution confirmed, with pre-registered predictions | Report where and why it fails (near-ties, calibration noise, acceptance variance), the regret, and the minimum calibration size that would have worked. The paper becomes "**limits of cost-model calibration**". Still a contribution; the sweep remains the recommendation | Headroom, controllers, cross-hardware data |
| **H4** No adaptive controller beats the fixed configuration (TOST within ±3 %) | "Equivalent within ±3 %; the headroom ceiling is X %, so little is left to win" | (a) A controller wins significantly: report it plainly as the recommended method, with its probe cost. (b) Inconclusive: "no difference detectable at n = 60; MDE = Z %" | Both are honest findings; review point 2 is closed either way |
| **H5** The T4 "ordinary decoding wins" result survives all three admission rules | Hardware-dependent sign flip (strongest claim) | "The apparent flip was produced by the strict exactness filter": the **M2 contribution**. Energy studies must state their admission rule, and we show by how much it changes the winner | H1 is tested on the other three devices without depending on the T4 |
| **H6** FP32 removes the T4 mismatches (M3) | "Exactness costs X % energy" (price of exactness) | Mismatches persist in FP32 → points to an implementation cause; the affected rows are excluded and the cause is reported as a threat to validity | Strict-rule results remain valid |
| **H7** The energy model fits each device (LOPO R² ≥ 0.9) and transfers (leave-one-device-out) | "Five parameters predict the optimum across hardware" | Per-device model only; transfer stated as a limitation; the regret numbers of H3 already show the practical consequence | Measurements and controllers |
| **H8** The measurement boundary changes the ranking of policies | "GPU-only measurement misleads": a strong methodological result | "Rankings are robust to the boundary": also useful, as it justifies GPU-only measurement in future work | Boundary table either way |
| **H9** The 7B model changes the decision (pre-registered) | Prediction confirmed → strong evidence for the model | Prediction wrong → reported with the reason; or no access → stated limitation | 1B results on four classes |
| **H10** Accuracy and lengths do not drive the conclusions | Conclusions identical per token, per request, and without capped runs | If they differ, report the per-request metric as primary for the affected task and say which conclusion depends on length | Review point 5 is closed either way |

### 9.4 Rules that keep negative results credible
- **Report precision, not just p-values:** every null comes with a CI and the MDE, so "no effect" can be told apart from "too noisy to tell".
- **Never drop a pre-registered analysis** because its result is unfavourable; exploratory analyses are labelled as such.
- **Abstract template with slots**, written on Day 1: one sentence per hypothesis, filled on Day 2 by the table generator, so the abstract cannot drift from the numbers.
- **Negative ≠ weak:** journals in this area (e.g. *Sustainable Computing: Informatics and Systems*, *IEEE Access*) publish careful negative and null results when the protocol is strong and pre-registered. The protocol is what we control; the outcome is not.

### 9.5 Worst case, stated honestly
If H2, H3 and H5 all fail (no savings anywhere, calibration unreliable, T4 flip an artifact), the paper is still: *"Under complete energy accounting on four hardware classes, layer-skip self-speculation of a 1B model does not save energy, adaptive controllers cannot recover what is not there, and a common exactness filter can create apparent hardware effects."* That is a publishable, citable negative result with a released protocol. It would rate about 5–6 / 10 instead of 7–8 / 10, but it answers all six review points.

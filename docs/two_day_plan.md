# Two-day execution plan (4–6 Dec 2026): final, checked version

This is the plan to execute. `final_plan.md` explains the ideas and the prior-work check; `master_plan.md` maps the six review points. This file corrects the errors found in both (§1), fixes the device set (§2), and gives an hour-level schedule with owners, acceptance criteria and a cut list.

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

## 3. What is fixed before any confirmatory run (`analysis_plan.md`, committed Day 0)

1. **Primary metric:** dynamic energy per committed token (idle subtracted). **Secondary:** energy per request; latency.
2. **Primary admission rule:** (b) margin-explained. A mismatch is allowed only if the FP32 reference top-2 margin at the first divergence is < 0.5 logits; any other mismatch excludes the config. Sensitivity: (a) strict, (c) task-equivalent.
3. **Equivalence margin (TOST):** ±3 % J/token; α = 0.05; Holm correction over the primary family (fixed vs ordinary, each controller vs fixed, calibrate-then-decide vs sweep optimum).
4. **Selection stability threshold:** freeze a config only if it wins ≥ 60 % of 1,000 prompt bootstraps; otherwise freeze the cheaper of the tied configs and report the tie.
5. **Calibrate-then-decide rule:** micro design (6 configs × 6 prompts), five-parameter fit, abstain if the CI of the best speculative saving includes 0.
6. **Pre-registered predictions:** per device, the calibration's decision is committed before that device's sweep; for the 7B run, the decision from the T4-1B cost ratios scaled by model size is committed before the 7B sweep.
7. **Disclosure:** the T4 development sweep was seen before this plan was written.

---

## 4. Schedule

### Day 0: today, 4 Dec (evening)
| Time | Who | Task | Output |
|---|---|---|---|
| now | Claude | Check the Kaggle run; download `results_t4.zip` when done | T4 data |
| +0:30 | Claude | **Phase 0 analyses** (CPU): all-config J/token on the T4 sweep, mismatch table by config × prompt, selection stability, calibration vs sweep under the same rule | `t4_phase0.md` |
| +1:30 | Claude | Margin script (E6) + run on the T4 mismatch prompts (FP32, CPU) | margins per divergence |
| +2:00 | Claude | `analysis_plan.md` (§3), commit, record hash | pre-registration |
| +2:15 | Claude | `review_runs.ps1 -Device` (E7); `.venv-xpu` setup (E8); `kaggle_code.zip` and `teammate.bundle` (git bundle of `review_fixes`) | runnable on all devices |
| +2:45 | **you** | Upload `kaggle_code.zip` as a private Kaggle dataset (or approve a push); send `teammate.bundle` + `docs/teammate_runbook.md` to the teammate; ask the teammate to start tonight | delivery |
| +3:00 | Claude | Kaggle **K2**: main rerun with the fix, frozen config from Phase 0 under the primary rule | starts overnight (~2 h) |
| overnight | teammate | 3050: `probe` → `micro` → (commit prediction) → `sweep` → `main` | 3050 data |
| overnight | this laptop | Arc iGPU: `micro` → (commit prediction) → `sweep` (plugged in, lid open, nothing else running) | iGPU data |

### Day 1: 5 Dec
| Time | Who | Task |
|---|---|---|
| morning | Claude | Kaggle **K3**: FP32 run of the mismatching configs (M3, ~45 min). **K4**: 7B INT8 reduced sweep if HF access was granted (prediction committed first) |
| morning | this laptop | CPU: `micro` → (commit prediction) → reduced `sweep` (~1.5 h) |
| midday | this laptop | Arc iGPU: reduced `main` (30 prompts, ~1.5 h) |
| afternoon | teammate | 3050: `headroom` (~1 h), then **unplugged** `boundary` (~1 h) |
| afternoon | this laptop | battery boundary study on the iGPU (unplugged, ~45 min) |
| all day | Claude (CPU) | Code: cross-device model comparison, leave-one-device-out, calibrate-then-decide regret with sequential stopping and transfer prior, M2 admission-rule report, M4 fastest-vs-greenest, M7 CO₂ table; offline HumanEval scoring with Docker for all devices |
| evening | Claude | All analyses run per device; figures; `results/review/final/` frozen |

### Day 2: 6 Dec
| Time | Who | Task |
|---|---|---|
| morning | team | Rewrite intro, method (calibrate-then-decide), related work (§2 of `final_plan.md`), threats to validity (P1–P10) |
| midday | team | Results sections from generated tables; wording chosen by the pre-registered outcome rules |
| afternoon | Claude | **Number audit**: every number in the paper traced to a JSON field by script; rebuttal letter mapping each review point → section → number |
| evening | team | Final read; tag the commit; Zenodo archive (code + JSON) |

---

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
2. 7B run (if HF access is not granted by Day 1 morning).
3. Transfer prior for calibration (keep sequential stopping).
4. iGPU reduced `main` (keep the iGPU sweep + calibration, which is enough for M1 and N1).
5. Battery boundary on the 3050 (keep it on this laptop).

**Never cut:** Phase 0, `analysis_plan.md`, the T4 main rerun, the 3050 sweep + main, calibration on every device, and the number audit.

---

## 8. Risks for these two days

| Risk | Probability | Fallback |
|---|---|---|
| XPU wheel does not work on this Arc iGPU | medium | CPU-only study on this laptop; iGPU stated as future work |
| Teammate cannot start tonight | medium | Day 1 run of sweep + main with `-Repeats 1` (~3 h); headroom from the sweep (dev oracle) |
| Kaggle queue delays (1 h seen today) | high | Submit K2 tonight, K3 + K4 together tomorrow morning |
| Phase 0 shows the T4 flip is an artifact | medium | Contribution 2 becomes "the apparent flip came from the exactness filter" (M2); M1 remains the centrepiece |
| CPU runs too slow | low | Drop to 8 prompts and 96 tokens; still enough for the calibration test |

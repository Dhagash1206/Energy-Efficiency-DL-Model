# Master plan v2: close every review point, and make the paper about something new

This plan replaces nothing. It ties `review_response.md` (fixes), `journal_plan.md` (story) and `novelty_plan.md` (extra studies) into one ordered plan, updated with what the first Kaggle T4 run showed on 4 Dec 2026. Every item names the review point it answers, the experiment, the test that decides it, and the sentence the paper may write afterwards.

---

## 0. What changed since the last plan

| Finding (T4 run, 4 Dec) | Why it matters |
|---|---|
| The development sweep froze **ordinary decoding (d0_k0)** as the best fixed config. On the RTX 3050 the winner was d4 with k=1–2. | The sign of the energy saving from self-speculation **flips with the GPU**. This is the strongest new result we have. To confirm from `p4_sweep.json`: size of the gap and whether it is outside noise. |
| **Six configs failed the greedy-exact check** in FP16 on the T4 (d4/d8/d12 with k=1 and k=3). | The common assumption "speculative decoding gives identical output" breaks on some hardware. Our protocol caught it; most papers would not have. |
| The micro-calibration predicted a **d4** config as best, the sweep chose d0_k0. | Either a near-tie or a mispredicting zero-sweep predictor. Both are reportable; we must check which. |
| `main` crashed (`dynamic_k` built `Action(0, 4)`). Fixed in `5bfbf7a` with tests. | Needs one short rerun of the main stage (about 2 h of GPU time). |

---

## 1. The paper's claim, sharpened

**Old claim (rejected by the review):** "static speculation dominates adaptive control."

**New claim:**
> *Whether self-speculative decoding saves energy is a property of the hardware, not of the method. On a laptop RTX 3050 the best fixed draft configuration saves energy; on a datacentre T4 none beats ordinary decoding. A five-parameter cost model fitted per device explains the sign flip and predicts the optimum from a short calibration. Under full energy accounting (probes, decisions, CPU, idle), the room for any adaptive controller is bounded by a cross-fitted oracle, and none of the published-style controllers we test reaches that bound.*

Each part answers a review point instead of arguing with it:
- "property of the hardware" turns comment 4 (one GPU) into the main result;
- "under full energy accounting" answers comments 3 and 6;
- "bounded by an oracle" and "does not reach it" replace "dominates" and "adaptive fails" (comments 1 and 2) with a measured ceiling and equivalence tests.

---

## 2. Novelty pillars (what a reviewer cannot find elsewhere)

| # | Contribution | Evidence needed | Status |
|---|---|---|---|
| **N1** | **Cross-hardware sign flip, explained.** Fit the energy model on each GPU; compare the cost ratios (draft pass / full pass, extra verified position / full pass); show the break-even acceptance α* is above the measured α on the T4 and below it on the 3050. | 3050 sweep (final), T4 sweep (have), a third device (teammate laptop) as an out-of-sample check | T4 sweep done; needs analysis + 3050 final sweep |
| **N2** | **FP16 breaks greedy exactness of self-speculation on some GPUs.** Mismatch rate per config and GPU, position of first divergence, effect on task accuracy, and whether FP32 restores exactness. | per-request `greedy_match`, `first_divergence` (already logged); one FP32 rerun of the failing configs on T4 | data partly in hand; FP32 run pending |
| **N3** | **Adaptation-headroom bound.** Cross-fitted per-prompt oracle over all fixed arms, with CIs, plus the theory linking headroom to acceptance variance and cost ratios. | `headroom_run.json` (T4 done; 3050 pending), `headroom_theory.py` | code done |
| **N4** | **Zero-sweep configuration choice.** A 90-second, 6-config calibration predicts the optimum without the 15-minute sweep, tested on every device (including a case where it fails). | `micro.json` + `p4_sweep.json` per device; `micro_calibrate --score` | T4 done; check result |
| **N5** | **The measurement boundary changes the answer.** GPU board vs CPU package vs whole laptop (battery) for the same work, and whether the ranking of policies changes. | `boundary_study.py` on the 3050, on battery | code done; run pending |
| **N6** | **Fair controller comparison under complete accounting.** UCB, Thompson, EXP3, dynamic draft length, DEL port, contextual selector, probe selector, all paying their probe and decision joules, against the frozen fixed config on identical prompts. | `p5_live.json` on 3050 and T4 | T4 rerun pending |

Positioning sentence (after reading EESD, BanditSpec, Dutta et al. 2026 in full): *prior adaptive-speculation work optimises speed and reports no energy; prior energy studies measure fixed methods on one device and evaluate no controllers. We measure controllers under full accounting on two hardware classes, bound what any controller can gain, and explain the hardware dependence with a fitted model.*

---

## 3. Review points: what we do, how it is decided, what we may write

### R1. Held-out set too small for "dominates"
- **Do:** 60 held-out prompts (30 GSM8K 5-shot + 30 HumanEval) instead of 4 runs; 2 repeats on the 3050, 1 on the T4. Seed-42 splits exclude every prompt seen in calibration.
- **Stretch:** raise to 100 prompts (50 + 50) on the T4 only if the rerun is fast; GSM8K test has 1,319 items, so this only costs time.
- **Decide with:** prompt-clustered bootstrap CIs (prompt = cluster, repeats nested); exact sign-flip permutation test; a minimum detectable effect (MDE) reported for each comparison so readers see what the sample could and could not detect.
- **Pre-register:** commit `docs/analysis_plan.md` (margins, tests, primary metric = J per committed token, secondary = J per request) **before** the final 3050 run, and quote its commit hash in the paper.
- **May write:** "on 60 held-out prompts, the fixed configuration's saving over ordinary decoding is X % [CI]". The word "dominates" goes away; replace with Pareto-frontier language backed by the CI.

### R2. Adaptive vs fixed is a null result
- **Do:** TOST equivalence test with a margin fixed in the analysis plan (proposal: ±3 % J/token, about the run-to-run SD seen in repeats), plus the one-sided bound "adaptive saves at most Y %".
- **Strengthen with N3:** compare every controller to the cross-fitted oracle. If the oracle headroom itself is under ~3 %, a null controller result is expected, and we can say *why*.
- **May write**, by outcome:
  - TOST passes → "adaptive and fixed are equivalent within ±3 %";
  - CI excludes 0 → report the winner plainly;
  - neither → "inconclusive at n = 60; MDE = Z %".
  Never "adaptive fails".

### R3. Overhead numbers do not match (0.0011 J vs 8 J)
- **Done in code:** one cost ledger; probe cost measured from paired observer runs; decision cost measured; all converted to J per request. On the old data: hurdle 8.14 J, adaptive − fixed = +1.06 J/request, verdict REJECT.
- **Paper:** one reconciliation table: controller compute (≈0.001 J) | probe cost (≈8 J) | total overhead | saving needed to break even. A sensitivity line shows the verdict for probe cost × {0.5, 1, 2}.
- **May write:** "probing costs about 8 J per request, four orders of magnitude more than the decision itself; a probe pays off only if it saves more than that, which none did".

### R4. One model, one GPU, two tasks
- **Hardware (now 2, aim 3):** RTX 3050 Laptop ✅, Tesla T4 ✅. Third: a teammate's laptop GPU running only the sweep and the micro-calibration (about 20 min), as the out-of-sample check for N1/N4.
- **Model size:** LayerSkip-Llama-2-7B or LayerSkip-Llama-3-8B on the T4 with INT8 weights (FP16 7B is about 13.5 GB and too tight on 15 GB). Reduced sweep (7 configs × 16 prompts × 1 repeat) plus the model fit with 32 layers. Needs Hugging Face access to that repository; ask now, because approval can take a day.
- **Third task (realistic lengths, natural EOS):** add CNN/DailyMail summarisation (LayerSkip itself reports on it) with 20 test prompts and a 128-token cap. Code: one loader entry in `run.source_file` + `TASK_STOP_STRINGS`.
- **May write:** "results on two GPU classes and two model sizes; a third device reproduces the model's prediction" (or, honestly, "does not").

### R5. 0/2 accuracy and runs to max_tokens
- **Done in code:** task stop strings, 5-shot GSM8K, energy per *committed* token, length and cap-hit statistics.
- **Do:** report accuracy on all 60 prompts with Wilson CIs (HumanEval via the Docker sandbox on the 3050 only); report the share of requests that hit the cap, per task and policy.
- **Sensitivity:** repeat the main comparison (a) excluding cap-hitting requests and (b) in J per request. If the conclusion holds in all three metrics, the length issue is closed.
- **Model quality:** the 1B LayerSkip checkpoint is a weak solver. Say so; the energy comparison is valid because all policies produce the same greedy tokens (where they match, see N2). The 7B run checks that a stronger model gives the same picture.

### R6. GPU-only energy, single-number sweep, no thermal or idle control
- **Done in code:** CPU package counter (EMI, Administrator shell), 1-second measurement windows, idle-power calibration and subtraction, 3 randomised repeats in the sweep with per-repeat SD, GPU temperature and clock per request, cooldown between requests.
- **Do:** the measurement-boundary study (N5) on battery for whole-laptop energy; on the T4 report NVML board energy only and state it, plus the host-power sensitivity curve (0–45 W).
- **May write:** "rankings are unchanged (or change) when CPU and whole-system energy are included", with the table.

---

## 4. Execution order (GPU time is the bottleneck)

### Kaggle T4 (30 h/week quota; about 6 h used)
| Order | Run | GPU time | Answers |
|---|---|---|---|
| K1 | Current run finishes (quant int8/int4, power limits, analyses) | ~1 h | R4, B2 |
| K2 | **Main-stage rerun** with fix `5bfbf7a`, reusing K1's frozen config (attach K1's output as notebook input) | ~2 h | R1, R2, R3, N6 on T4 |
| K3 | FP32 rerun of the 6 mismatching configs, 16 prompts | ~45 min | N2 |
| K4 | 7B/8B INT8 reduced sweep + model fit (after HF approval) | ~2–3 h | R4 |
| K5 | (stretch) 100-prompt main on T4 | ~3 h | R1 |

### RTX 3050 (teammate's laptop, Administrator shell, charger in, Best performance)
> Correction (4 Dec): the machine this plan was written on has no NVIDIA GPU. See `two_day_plan.md` for the corrected device matrix.
| Order | `scripts\review_runs.ps1 -Stage …` | Time | Answers |
|---|---|---|---|
| L1 | `probe`, then commit `analysis_plan.md` | 10 min | R1 pre-registration |
| L2 | `sweep` (3 repeats) | ~1 h | R6, N1 |
| L3 | `micro` | 3 min | N4 |
| L4 | `main` (60 prompts × 2 repeats) | ~3–4 h (overnight) | R1, R2, R3, R5, N6 |
| L5 | `headroom` | ~1 h | N3 |
| L6 | `boundary` (unplug charger) | ~1 h | R6, N5 |
| L7 | `dvfs`, `quant` (if time) | ~2 h | B1, B2 |

### Teammate laptop (third device)
`-Stage probe`, `-Stage sweep -Repeats 2`, `-Stage micro`: about 30 min. Send them the branch as a git bundle, so nothing has to be pushed.

---

## 5. Code still to write (small, all CPU-side)

| Item | File | Size |
|---|---|---|
| Greedy-mismatch report: rate by GPU × config × dataset, first-divergence histogram, accuracy impact | `review_analysis.py` (new section) | ~80 lines |
| Cross-device model comparison: fit per device, cost ratios, α* vs measured α, predicted vs measured optimum | `energy_model.py --compare a.json b.json` | ~60 lines |
| CNN/DailyMail loader and stop rule | `run.py` | ~30 lines |
| Kaggle main-only rerun cell (applies patch + fix, reads frozen config from input) | notebook | 1 cell |
| `analysis_plan.md` (pre-registration) | docs | 1 page |

---

## 6. Figures and tables (journal version)

1. Pipeline with all three energy boundaries.
2. **Sweep on both GPUs side by side**: J/token vs latency, error bars across repeats; the d0_k0 point highlighted on each.
3. **Cost-ratio and break-even figure**: α* per config on each GPU against measured α (the N1 explanation).
4. **Headroom bar chart**: frozen fixed, per-dataset oracle, cross-fitted oracle, each controller; % vs fixed with CIs.
5. Forest plot of paired differences with the TOST margin drawn.
6. **Greedy-exactness table** (N2): mismatch rate per config and GPU, FP16 vs FP32.
7. Measurement-boundary table (N5) and host-power sensitivity curve.
8. Overhead reconciliation table (R3).

---

## 7. Rebuttal letter skeleton

For each comment: *what the reviewer said → what we changed → where in the paper → the new number*. Example for comment 4: "We added a datacentre GPU (Tesla T4) and a 7B model. The best fixed configuration differs between the GPUs (d4/k1–2 vs ordinary decoding), which became our main result (§5.2, Fig. 2–3); a fitted cost model explains the difference."

---

## 8. Risks

| Risk | Fallback |
|---|---|
| T4 gap between d0_k0 and the best speculative config is inside noise | Say "no speculative config is distinguishable from ordinary decoding on the T4"; N1 becomes "the saving shrinks to zero", still a hardware dependence |
| No HF approval for 7B/8B in time | Report the 1B result on two GPUs; model size becomes stated future work |
| Kaggle quota or queue delays | K2 (main rerun) has priority; K4 and K5 can slip |
| EMI counter unavailable | Battery boundary study covers whole-system energy; host-power sensitivity covers the rest |
| Micro-calibration mispredicts | Report the failure and when it happens (near-ties); keep the sweep as the reference |

---

## 9. Rules for the paper
- No "first" before reading EESD, BanditSpec and Dutta et al. 2026 in full.
- Report the cross-fitted oracle, never the naive one.
- Do not mix runs with and without task stops in one table.
- Do not change the frozen configuration or the analysis margins after seeing held-out results.
- Every number in the text is generated from the result JSON, not typed by hand.

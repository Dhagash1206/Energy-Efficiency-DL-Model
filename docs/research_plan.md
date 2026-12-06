# Research plan v2: when, why, and how early-exit self-speculation saves energy on everyday hardware

Version 2, Friday 5 Dec 2026 (afternoon). Replaces v1 of the same morning. Written before any of the runs
below. Submission: Saturday 6 Dec (two_day_plan.md). Heavy laptop measurements run only at night.
Everything not done by the deadline moves to "limitations and future work", in the priority order of §7.

---

## 1. What the paper should be

**Old framing (reviewed):** "LayerSkip saves 13 % energy on one GPU; adaptive control does not help."
A single-device effect size, partly produced by measurement artefacts (D1–D4), with an unexplained null.

**New framing:** *Energy of early-exit self-speculative decoding is predictable from model structure:
a zero-measurement cost model explains when it saves (and when it cannot) across devices and models,
and turns the configuration choice into a calculation instead of a search.*

**Research questions**
- RQ1 *(explain)*: what determines the energy saving of early-exit self-speculation at batch 1 on
  consumer and edge hardware?
- RQ2 *(predict)*: can the best configuration on a new device be chosen without measuring energy on it?
- RQ3 *(improve)*: which bottleneck, once identified, can be removed without changing outputs?
- RQ4 *(bound)*: when can an online controller beat a fixed calibrated choice at all?

**Position against prior work (checked today)**

| Work | What it does | What it does not do (our gap) |
|---|---|---|
| Ma et al., *Only Accepted Tokens Count* (arXiv 2610.40287) | Energy of speculative decoding, 11 models, H100/H200, batch 1–64; saving ∝ accepted tokens | No self-speculation/early exit; datacenter GPUs only; no predictive model; no controllers |
| Niu et al., *Token-Energy Law* (arXiv 2610.28576) | Affine J/token law (bytes + time), within 3.7 % | No speculation; calibrated per model and hardware; GH200/GB300 only |
| Chordiya, *Lossless but Not Free* (arXiv 2607.17283) | Speculative decoding anatomy on an Apple laptop | Time only (no energy); separate draft models; self-speculation is future work |
| Wilkins et al. (arXiv 2504.17674) | Speculative decoding saves energy only at batch ≤ 16 | No early exit; no consumer CPU/iGPU |
| Leviathan-style speedup formula; *Decoding Speculative Decoding* (arXiv 2402.01528) | Analytical speedup with i.i.d. acceptance | Known to mispredict tokens per cycle; time, not energy; separate drafts |
| LayerSkip (Elhoushi et al. 2024), SWIFT (ICLR 2025), PELM (arXiv 2609.09662) | Self-speculation speedups; PELM adds DVFS on-device | No cross-device energy audit, no zero-measurement model, no LM-head analysis |
| FR-Spec (Zhao et al., ACL 2025) | Reduced draft vocabulary for EAGLE-style drafts (speed) | Not for early-exit self-speculation; not energy |

**Claimed contributions (each tied to a hypothesis in §3)**
1. A cross-device energy audit of early-exit self-speculation (datacenter-class T4, laptop CPU, laptop
   iGPU, two laptop RTX GPUs; 1B–8B models) with exact outputs under a stated admission rule. (H6, H8)
2. A **zero-measurement cost model**: parameter counts + acceptance (a model property) predict the energy
   ratio of every configuration on memory-bound devices, without fitting. (H1, H7)
3. The **LM-head bottleneck** of small large-vocabulary models, and a lossless fix. (H2, H3)
4. A **break-even bound** showing why online controllers cannot beat a calibrated fixed choice at this
   headroom, and a model-based controller that needs no energy probes. (H4)

---

## 1b. Progress log (Friday afternoon, all light analysis; no laptop measurement runs)

| Item | Result | File |
|---|---|---|
| H1 cost model | passes T4 1B, iGPU 1B, T4 7B with zero parameters; CPU fails | `results/review/h1/cost_model_check.md` |
| H1-CPU | two causes rejected (compute-bound verify, repeated head); kernels match the model; excess is variable between prompts/runs → CPU clock state suspected; partly resolved | `results/review/h1/cpu_investigation.md` |
| H7 transfer (post hoc) | T4→iGPU and iGPU→T4: regret 0 %, MAE 0.023–0.032; i.i.d. formula misses tokens/cycle by 10–15 % | `results/review/h1/transfer_check.md` |
| Predict-then-verify (post hoc) | model's pick vs ordinary on 16 calibration prompts: deploy T4 0.727 (0.68–0.80), iGPU 0.748 (0.71–0.81), 7B 0.527 (0.47–0.63); abstain CPU 1.003 (0.94–1.09): right on all four, incl. the iGPU where the pre-registered rule abstained | analysis in this log |
| H4a bound | J/token varies 27 % between prompts of one config but 0.8 % between repeats; an unpaired learner needs 445–2777 requests per arm; break-even 27k–167k requests vs 60 available | `results/review/h1/controller_bound.md` |
| H4c controller | `adaptive_drafts="model"` (configs `dX_kmK`): k per cycle from the request's own per-position acceptance + parameter-count draft cost; exact (tests), adapts 0–6 on real prompts | `engine._model_k`, `tests/test_model_k.py` |
| H7 prospective predictions | RTX 3050/4050 best d4_k2 (0.751), CodeLlama-7B d4_k3 (0.535), Llama3-8B int8 d4_k3 (0.584), committed before results | `docs/prediction_h7.md` |
| Run A (H2, T4) | **pass on energy and acceptance.** 12 calibration prompts, 128 tokens: d4_k3 J/token 1.000 (full head) → 0.873 with an 8k draft head (−12.7 %), d4_k2 1.081 → 0.882 (−18.4 %); 16k/32k slightly worse than 8k. Acceptance unchanged (0.609 → 0.610, 0.685 → 0.686). Exactness: no new mismatch (d4_k3 differs on the same 2 near-tie prompts with every head; d4_k2 exact). Against the lean ordinary loop (1.162 J/token): d4_k3 0.861 → 0.751, d4_k2 0.930 → 0.759. Job's automatic pick printed "none" because of a too-strict rule (deviation D5); 8192 used for run B | `results/review/t4_improve/diag_1b_dv.md`, `runA_improve_log.txt` |
| Break-even law (H1) | **pass on T4, iGPU, 7B; partial on CPU.** Algebra: tokens per cycle = 1 + alpha k_eff, so the cost model gives ratio < 1 exactly when draft cost c < acceptance alpha (CPU: c < alpha - gamma/k_eff). Sign of the saving, per configuration: T4 12/12, iGPU 11/12, 7B 7/7, CPU 2/6 (5/6 with gamma). Per request, paired with ordinary decoding of the same prompt: T4 87 % (97 % where abs(alpha - c) > 0.1, Spearman 0.94), iGPU 82 % (91 %, 0.86), 7B 96 % (100 %, 0.97), CPU 54 % (0.70) | `results/review/h1/breakeven.md` |
| Head-size ablation (H2) | **ranks, fails accuracy.** Predicted from head size alone vs measured (run A): MAE 0.065 (criterion 0.05 not met), Spearman 0.90. Predicted −17 to −27 %, measured −8 to −18 %; 8k/16k/32k nearly equal (fixed cost the model omits). Break-even head V* above the full vocabulary: the full head already saves at this acceptance | `h1/breakeven.md` §3 |
| Calibration payback (H4a) | Deploy iff H s_LCB E_req > E_cal. T4 committed d4_k2: calibration = 26 ordinary requests, lower bound 17.2 %, payback H* = 153 requests; net −9 % / +15 % / +17 % at 100 / 1,000 / 10,000 requests. iGPU: strict rule abstains; margin rule (post hoc) H* = 205. CPU abstains (bound −2 %). Online learner, same accounting: 26,835–167,463 requests | `results/review/h1/payback.md` |
| Run B, I2 (1B, 200 held-out prompts x 2, T4) | **8k head makes the saving hold without the token cap.** Full head: d4_k2 0.888 (0.862–0.918) of lean ordinary over all requests, but 1.006 (0.982–1.032, equivalent) on requests that ended before the 256-token cap; d4_k3 1.085 uncapped (worse). 8k head: d4_k2 0.851 (0.825–0.881) all, **0.946 (0.924–0.970) uncapped**; HumanEval 0.893 uncapped, GSM8K 0.984 (inconclusive). Mismatches vs ordinary: d4_k2 22/400, d4_k3 6/400; GSM8K accuracy (3/100) and HumanEval pass@1 (6/100) identical for every policy and head (`*_analysis_he.md`) | `t4_improve/heldout_large_analysis.md`, `heldout_large_dv_analysis.md` |
| Run B, I4 (CodeLlama-7B, T4) | **H7 config pass, level miss.** Predicted best d4_k3 0.535; measured best d4_k3 0.602 (0.502–0.736), regret 0 %; acceptance lower than the Llama2 proxy (0.52 vs expected higher), so the level is 0.067 above the prediction, the wrong side of the stated expectation. Cost model on the measured acceptance: MAE 0.028, Spearman 1.00 (pass). Held-out 60 prompts: d4_k3 0.665 (0.627–0.706), 0.740 uncapped; 3/60 mismatches. GSM8K 5/30 and HumanEval pass@1 6/30 for every policy (rescored 6 Dec: the first scoring passed `--sp-leading-space` to completions that already had their space, so every program was over-indented and 1/30 passed) (equal; the absolute HumanEval figure is far below CodeLlama-7B's reported level, so check the prompt format before quoting it). Strict and margin rules both chose ordinary: every speculative config differs on gsm8k-train-5876 and no FP32 replay was run for the 7B, so no mismatch is explained by a margin | `t4_improve/phase0_codellama7b.md`, `cost_model_codellama7b.md`, `heldout_codellama7b_analysis.md` |
| Run B, I5 (Llama3-8B int8, T4, 6 prompts) | **ranking pass, level miss (stated boundary).** Predicted best d4_k3 0.584; measured d4_k3 0.704 of engine ordinary (0.730 of the lean loop), best of the three tested (d8_k3 0.762, d16_k3 0.879). Draft head 16k: d4_k3 0.645 (−8 %), smaller gain than the 1B as predicted. int8 outputs not exact even for hf_generate (int8 kernels), so exactness is not assessed here | `t4_improve/diag_llama3_8b_int8.md` |
| Run B, I3 (controllers with sweep priors, T4 1B) | **adaptive still loses to fixed.** J/token: fixed 1.305, adaptive 1.335 (+2.3 %), bandit 1.356, ordinary 1.496 (fixed saves 12.7 %). Probe economics: reject | `t4_improve/p6_prior_controllers.md`, `review_stats_prior.md` |
| Run C (Kaggle V11, FP32 margin replay of the 1B held-out mismatches) | **every mismatch is an FP16 near-tie.** Full head 22 pairs (44 requests), 8k head 14 pairs (28): all reproduced, all with FP32 top-2 margin < 0.5 logits (0.0002–0.0163), all exact when both decoders run in FP32; the FP32 argmax sides with ordinary in 13/22 (9/14) and with speculative in 9/22 (5/14). The 8k head's pairs are the full head's prompts and positions: it adds no difference of its own | `t4_margins/README.md` |
| Laptop iGPU overnight 5-6 Dec (`final_xpu/`, stages fair, cap, base) | **saving holds without the cap; exactness does not.** fair (P5, 30 held-out): fixed d4_k2 2.63 J/token vs ordinary 3.06 (−14 %), adaptive 2.73, dynamic_k 2.54; probes rejected (P6). cap 512: d4_k2 0.781 (0.711–0.898) of ordinary, 0.884 (0.807–0.977) uncapped. base (lean ordinary, cap 256): d4_k2 0.816 (0.764–0.890), 0.885 (0.819–0.956) uncapped. But d4_k2 differs from ordinary on 14/30 requests (iGPU FP16), so the P4 selection disqualified it and kept ordinary. Stage dv failed at 03:34 (form-feed bug in `review_runs.ps1`, fixed 1cb3961) and was rerun 07:22-07:55, OK | `final_xpu/p5_fair.md`, `p6_fair.md`, `cap512_analysis.md`, `heldout_lean_analysis.md` |
| Laptop CPU overnight 6 Dec (`final_cpu/`, stages base, dv) | **no saving at full vocabulary; the reduced head gives one.** base (lean ordinary, cap 128): d4_k3 0.978 (0.922–1.039, inconclusive), 1.037 uncapped; 0/30 mismatches. dv (6 requests, vs engine ordinary; lean hf_loop 0.954): full head 1.017, 16k head **0.868**, 32k 0.898, 8k 0.924, all exact, acceptance 0.48 for every head. The CPU clock differs by 9.9 % between the dv configurations (8k ran at 892 MHz, 16k at 980), so the 8k-vs-16k order is not established | `final_cpu/heldout_lean_analysis.md`, `diag_dv.md`, `clock_summary.md` |
| Laptop iGPU dv (rerun 6 Dec 07:22-07:55, `final_xpu/diag_dv.md`, 12 prompts, 128 tokens) | **reduced head helps on the iGPU too.** d4_k2 vs engine ordinary (lean hf_loop 0.992): full head 0.743, 8k head **0.645**, 16k 0.653, 32k 0.680; 8k cuts J/token 13.3 % vs the full head (T4: 18.4 %) with acceptance unchanged (0.712 vs 0.708). Not exact (iGPU FP16, as in every iGPU speculative run). CPU clock gap 7.2 % between configurations (flag; weak indicator for iGPU-bound work) | `final_xpu/diag_dv.md`, `clock_summary.md` |
| iGPU FP32 margin replay (6 Dec 08:25-09:12; `exactness_margins.py --device xpu --fp32-device cpu`) | **every iGPU mismatch is an FP16 near-tie too.** heldout_lean (cap 256): 14 d4_k2 pairs, 14 reproduced on the iGPU, 14 with FP32 top-2 margin < 0.5 logits (0.011–0.201; FP16 0–0.1875), 14 exact when both decoders run in FP32; FP32 argmax = ordinary 8, speculative 5, neither 1. cap512: the same 14 prompts with identical results. Margins are about 10x the T4's (iGPU FP16 is coarser), still 2.5x or more below the threshold. FP32 greedy equals the iGPU FP16 ordinary output on only 3/14 prompts: iGPU FP16 drifts from FP32 even without speculation. So the iGPU saving is exact up to FP16 rounding, as on the T4; a near-tie-aware selection rule would admit d4_k2 there. Torch from `.venv-xpu` stopped loading c10_xpu.dll after 07:55 (WinError 1920); the replay preloads the SYCL chain (scratchpad `preload_run.py`, not in the repo) | `final_xpu/margins_heldout_lean.json`, `margins_cap512.json` |
| RTX 4060 Laptop team run (teammate 2; the laptop is an RTX 4060, not the planned 4050; 6 Dec 12:18-16:24, driver 616.56, 75 W power limit) | **H7 prospective test PASS**: predicted best d4_k2 = measured best (margin/unfiltered rule), regret 0 %, MAE 0.027, Spearman 0.99 (criteria <= 2 %, <= 0.05, >= 0.8; the prediction was written for the 3050/4050 and uses no device data, so it applies unchanged). Decision commit 723cbe6 at 12:21:01, first sweep request 12:21:45; bundle verified, committed decision.json identical to the zip's. Sweep vs engine ordinary: d4_k2 0.721 (0.665-0.803), d4_k3 0.739 (strict winner, 0 mismatches); every mismatched (config, prompt) pair is explained by the margin, ordinary itself included (HumanEval/50, gsm8k-train-6980). **Calibrate-then-decide abstained** (CI of the saving -0.027 to 0.298 includes 0): regret 35 % (strict) / 39 % (margin); the 31-request micro calibration is too short on this GPU, while the zero-fit H7 prediction picked the right configuration. Held-out lean, cap 256: d4_k2 0.846 (0.796-0.913), uncapped 0.936 (0.887-0.983); cap 512: 0.755 (0.705-0.834), uncapped 0.892 (0.854-0.934); 2 mismatches; GSM8K accuracy equal (0.067, 30 prompts). dv vs engine ordinary: full head 0.706, 8k 0.626, 16k 0.631, 32k 0.646 (8k -11 % vs full, acceptance 0.685 -> 0.686). Controllers: fixed saves 22.3 J/request vs ordinary (CI 12.2-35.4), adaptive = ordinary (CI crosses 0), REJECT PROBES. Headroom: per-prompt cross-fit ceiling 4.3 % (0.9-7.4) over d4_k2. Energy model R^2 0.985 in sample. No battery part (boundary.json missing). Deviation (`run_deviation.txt`): the cap stage crashed in baseline selection (no zero-mismatch configuration at 512 tokens; ordinary and d4_k2 both have near-tie mismatches) and the teammate patched it locally to measure only; analysis on resume reuses finished reports. The patch is not in the zip; the measurements are unaffected (the selection output is discarded) | `results/review/rtx4060/`, `final/final_check.md`, `final/cross_device.md` |
| CPU clock log (both laptop folders) | median effective clock 938 MHz on CPU runs (15 % of busy samples below 90 % of the median), 420 MHz on iGPU runs. Flag (> 5 % gap between configurations): CPU diag_ordinary 4.2 % (pass), CPU diag_dv 9.9 % (flag); iGPU diag_ordinary 25.3 %, p5_fair 22.1 % (the CPU core clock is a weak indicator for iGPU-bound work). Held-out requests carried no timestamps until 6 Dec (fixed in `baseline_selection.py`), so `heldout_lean`/`cap512` are not in the summary | `final_cpu/clock_summary.md`, `final_xpu/clock_summary.md` |
| Run B | ready: 200-prompt held-out × 2 repeats (H3, H4c), CodeLlama-7B (H5/H7), Llama3-8B int8, controllers with priors (H4b) | `scripts/kaggle_improve.sh`, `configs/review_heldout_large.json` |

## 2. What we know (evidence so far)

| Finding | Evidence | File |
|---|---|---|
| Zero-parameter model fits T4 1B, Arc iGPU 1B, T4 7B | MAE 0.036 / 0.035 / 0.017; Spearman 0.94 / 0.98 / 1.00; regret ≤ 0.5 % | `results/review/h1/cost_model_check.md` |
| Model fails on CPU | MAE 0.168, Spearman 0.60; a constant +0.38 pass per cycle fits (post hoc) | same |
| Energy follows time on all three devices | power ratio spec/ordinary 0.99–1.01 | sweeps |
| Acceptance transfers across devices | T4 vs iGPU per-config acceptance within ~0.03; iGPU predicted from T4 acceptance only: MAE 0.032, Spearman 0.99, correct best config | analysis today |
| 1B LM head = 21 % of a pass; 7B = 2 % | parameter counts | cost_model_check |
| 1B saving lives in capped runs | without capped runs 0.99–1.02 | t4, t4_diag |
| 7B saves 26–35 % held-out | 0.652 (0.61–0.70), uncapped 0.740 | t4_diag |
| Adaptive ran ordinary 120/120 | one-sample arm scores, pessimistic noise term | E1 |
| Headroom tiny | per-prompt oracle 11.6 % over fixed; probes 5.7–6.5 J/request | t4 headroom |
| CPU verification costs ~1.5 passes in the loop, ~1.13 in isolation | profiles today; not compute-bound verify (0.97–1.16 for 2–5 tokens), not repeated head (+0.06 pass) | scratchpad timings |

---

## 3. Hypotheses: pass criteria, the experiment, and what happens if it fails

Thresholds are fixed now. Each hypothesis gets **one** time-boxed rework; a second failure is reported
with its mechanism. Post-hoc additions are labelled as such.

### H1 — Zero-parameter cost model (RQ1)
ratio = (k_eff·c_draft + 1)/(tokens per cycle), c_draft = (d·layer + head)/pass.
- **Pass:** MAE ≤ 0.05 and Spearman ≥ 0.8 per device/model point. *Now: 3 of 4 pass.*
- **Deepen:** (a) add the KV-cache read term (bytes per token grow with context; matters for long
  prompts on the 1B) and test it on prompt-length bins; (b) replace the measured tokens/cycle with a
  prediction from per-position acceptance (shows why the i.i.d. formula fails); (c) add the new points
  (CodeLlama-7B, Llama3-8B, RTX 3050/4050) as **out-of-sample** tests, predictions written before runs.
- **If it fails on a new point:** classify the failure (compute-bound device, throttling/clocks,
  quantised kernels, per-cycle software overhead) and report the boundary of validity.

### H1-CPU — Why the CPU breaks the model (investigation, time box 45 min)
Candidate causes, each with a discriminating test (timing only, light):
1. Cache format conversion (legacy ↔ DynamicCache, `torch.cat` copies) per call → profile with
   `torch.profiler` per operator inside the real loop; compare copy time per cycle vs per ordinary step.
2. Shape-dependent CPU kernels (oneDNN creates/chooses kernels per new M = k+1; ordinary always M = 1)
   → time the remainder with the same shape repeated vs varying shapes.
3. Remainder recomputation of the exit-layer hidden states / attention-mask building for multi-token
   blocks → time `forward_remainder` pieces separately.
4. Thread-pool behaviour (small vs large GEMMs) → repeat with 4/8/all threads.
- **Pass:** one cause accounts for ≥ 70 % of the 0.38-pass gap.
- **Then:** if it is software (1–3), a fixed-shape/static-cache verify path is a fix and becomes part
  of RQ3; if it is hardware (4), it is a device property and the model gets a stated CPU term.

### H2 — The LM head is the 1B bottleneck; a reduced draft vocabulary removes it (RQ3)
- **Prediction:** 16k ids cut the d4 draft step from 0.41 to about 0.23 pass, so speculative cost per
  token drops 20–24 % on memory-bound devices if acceptance holds.
- **Experiment:** Kaggle run A (I1): d4_k2/d4_k3/d8_k3 × {full, 32k, 16k, 8k}; plus the same on the iGPU
  and CPU tonight (10 min each). Also log **subset coverage** (share of ordinary output tokens inside
  the subset) — it should predict any acceptance loss.
- **Pass:** ≥ 10 % lower J/token than the full head, acceptance −2 points at most, 100 % exact outputs.
- **If it fails:** acceptance loss → frequency-ranked subset from a larger calibration corpus;
  no time gain → time the head alone on the T4 (launch-bound?) and combine with the CUDA-graph drafter.

### H3 — With the fix, the 1B saves energy outside capped runs (RQ3)
- **Experiment:** run B, held-out set enlarged to ~200 prompts (power: ±0.03 CI half-width), 2 repeats,
  randomised order, lean ordinary baseline.
- **Pass:** uncapped ratio < 0.95, CI excludes 1 (Holm).
- **If it fails:** report the boundary: the 1B saves only on long outputs; give saving vs output length
  and show the cost model predicts the crossover.

### H4 — Online control cannot pay at this headroom; a model-based controller does not need to (RQ4)
- **H4a (bound, analysis only):** a controller gains at most headroom − probe cost per request; with
  11.6 % headroom and 5.7–6.5 J probes, derive the break-even number of requests and check every
  measured controller falls inside it.
- **H4b (calibrated priors, run B):** adaptive with sweep priors is equivalent to fixed (TOST ±3 %).
- **H4c (stretch, model-based dynamic k):** choose k each cycle from the running acceptance of the
  current request and the cost model — acceptance is observed for free, so no energy probes are paid.
  Pass: ≤ fixed (TOST) and better than the bandits.
- **If they fail:** the paper's controller claim becomes the bound: "a calibrated fixed choice is
  sufficient on these devices", which answers review point 2 with a reason.

### H5 — Generality across models (RQ1/RQ2)
- **Predictions (before running):** CodeLlama-7B (32k vocab, head 2 %) ratio ≤ 0.75 like Llama2-7B;
  Llama3-8B (128k, head ≈ 6.5 %) between 1B and 7B; reduced head helps the 8B less than the 1B.
- **If it fails:** separate acceptance (model) from cost (int8 kernels) effects.

### H6 — Calibrate-then-decide transfers across devices (RQ2)
- **Pass:** regret ≤ 2 % or correct abstention on every device. Disclose the strict/margin mismatch
  and give the margin-consistent decision as a post-hoc analysis.

### H7 — Zero-measurement transfer (RQ2, new, strongest method claim)
Acceptance measured once (on any device) + parameter counts → best configuration on a new
memory-bound device without energy measurement there.
- **Evidence so far (post hoc):** T4 acceptance → iGPU: MAE 0.032, Spearman 0.99, correct best.
- **Prospective test:** before opening the RTX 3050/4050, CodeLlama-7B and Llama3-8B results, commit
  predicted best configs and ratios from acceptance measured elsewhere (`docs/prediction_*.md`).
- **Pass:** regret ≤ 2 % on each new point. Compare with the micro-calibration rule (needs 90 s of
  measurement per device) and with the sweep (needs the full grid).

### H8 — Measurement validity (all RQs)
- Energy follows time: power ratio within ±2 % on every device (else report power separately).
- Throttling: report clock per request; sensitivity analysis excluding requests below the median clock;
  for the 7B, compare ordinary vs speculative at matched clocks.
- Static vs dynamic: report idle-subtracted and total energy; idle baseline per run.
- Boundary: GPU board (NVML) vs CPU package (EMI, includes the iGPU); add CPU package as secondary meter
  on the laptop GPUs so the RTX results include host energy.
- Exactness: token-identical outputs per request; FP16 near-ties explained by the FP32 margin replay.

---

## 4. Scope statements (to pre-empt the next review)

- **Batch 1, single stream.** Consumer/edge use; prior work shows savings vanish at batch > 16
  (arXiv 2504.17674, 2610.40287). We say so, and do not claim server results.
- **Greedy decoding** (exactness is checkable). Sampling is future work.
- **Base models, short benchmarks.** Accuracy is the base model's; outputs are identical, so the method
  does not change accuracy. CodeLlama-7B gives a more realistic code workload.

---

## 5. Experiments and runs

| Run | Where | Content | Tests | Length |
|---|---|---|---|---|
| A | Kaggle T4 | I1 reduced draft vocabulary on calibration prompts | H2 | ~45 min |
| Night | Laptop | iGPU fair/cap/base, CPU base, `diag_ordinary --draft-vocab` on iGPU and CPU | H1, H2, H6, H8 | ~8 h |
| B | Kaggle T4 | 200-prompt held-out (fix + lean baseline, 2 repeats), controllers with priors, CodeLlama-7B chain, Llama3-8B int8 diagnostic | H3, H4b, H5, H7 | ~4 h |
| Teammates | RTX 3050/4050 | existing runbook | H1, H6, H7 out-of-sample | — |
| Light (today) | Laptop CPU | H1-CPU profiling, H1 KV term on existing data, H4a bound, H7 predictions committed | H1, H4a, H7 | ~2 h |

---

## 6. Analysis and writing plan

- **Figures:** (1) predicted vs measured ratio, all devices/models, one panel (H1/H7 headline);
  (2) cost breakdown per configuration: layers / head / verify (explains 1B vs 7B);
  (3) saving vs output length, capped vs uncapped (H3 boundary); (4) controller results vs the bound (H4);
  (5) acceptance vs k per model (acceptance is device-independent).
- **Statistics:** prompt-cluster bootstrap CIs, Holm across the primary family, TOST ±3 % for
  equivalence claims, power statement for the enlarged held-out set.
- **Internal review before submission:** a skeptic pass on the draft (agentic-council Skeptic +
  Architect lenses) to find over-claims; number audit (every number traced to a JSON file).
- **Reproducibility:** pinned revisions, run manifests, `docs/analysis_plan.md` deviations D1–D4 and
  post-hoc labels, one script per figure.

---

## 7. Priority order if time runs out

1. H1 written up with the existing 3 passing points + H7 post-hoc transfer (already have the data).
2. Run A → H2 verdict.
3. H1-CPU cause (light) and H4a bound (analysis only).
4. Run B: H3, H4b, H5, H7 prospective.
5. Laptop/teammate points as out-of-sample tests.
6. H4c model-based controller (stretch; otherwise future work).

If the professor allows an extension, items 4–6 are completed fully, including the reworks.

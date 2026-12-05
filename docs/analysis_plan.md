# Analysis plan (pre-registration)

**Status:** fixed on Thursday 4 Dec 2026, before any confirmatory run. The git commit that adds this file is cited in the paper; any later change to this file is listed in the paper as a deviation, with its reason.

**Study:** "Should Your Hardware Speculate? Calibrate-then-Decide for Energy-Efficient Self-Speculative Decoding" (LayerSkip Llama-3.2-1B; 7B only if access arrives).

**Disclosure.** Before this plan was written, we had seen these T4 data: the development sweep (`p4_sweep.json`), the 90-s micro calibration, the headroom study and the INT8/INT4 sweeps. The T4 `main` run crashed before measuring anything held out (fixed in `5bfbf7a`). No held-out data from any device had been seen. The T4 development data are therefore **exploratory**. Everything below that uses held-out prompts, or any device other than the T4, is **confirmatory**.

---

## 1. Devices and energy boundaries

| Device | Boundary (primary) | Secondary boundary |
|---|---|---|
| RTX 3050 Laptop | NVML GPU board energy | CPU package (EMI); battery discharge (boundary study) |
| Tesla T4 (Kaggle) | NVML GPU board energy | none (host not visible; stated as a limitation) |
| Intel Arc iGPU (Core Ultra 7 155H) | CPU package energy (EMI; includes the iGPU) | battery discharge |
| Intel Core Ultra CPU | CPU package energy (EMI) | battery discharge |

Idle power is measured for 60 s before each run (and again after it) with nothing else running. The mean of the two is subtracted (dynamic energy). Raw energy is reported too.

## 2. Metrics

- **Primary:** dynamic energy per committed token (J/token, idle subtracted), aggregated as total energy / total tokens over prompts.
- **Secondary:** energy per request; latency per token; task quality (GSM8K exact match, HumanEval pass@1 scored offline in Docker).
- Every per-token result is also reported per request, and once more with the runs that hit the token cap excluded (H10).

## 3. Admission rule for speculative configurations (exactness)

A configuration is *admissible* on a device if its output matches greedy ordinary decoding at the same precision.

- **Primary rule (b): margin-explained.** A mismatch on a (configuration, prompt) pair is allowed only if the replay (`exactness_margins.py`) shows that the FP32 reference top-2 logit margin at the first diverging token is **< 0.5 logits**. Any other mismatch excludes the configuration on that device. A pair that cannot be replayed counts as unexplained.
- **Sensitivity:** (a) strict, where any mismatch excludes the configuration; (c) task-equivalent, where a mismatch is allowed if the task answer is unchanged.
- The T4 fixed baseline is frozen from the **development** sweep under rule (b) (`phase0.py --margins`). The T4 held-out `main` runs only after that decision is committed.

## 4. Selection of the fixed baseline

- The winner is the lowest J/token among admissible configurations on the development prompts.
- **Stability:** 1,000 bootstrap resamples of the development prompts, with admissibility recomputed in each resample. Freeze the bootstrap winner if it wins in **≥ 60 %** of resamples. Otherwise, freeze the full-sample winner and report the tie with the shares.

## 5. Calibrate-then-decide (the proposed method)

1. Micro design: 6 configurations, (0,0), (4,1), (4,3), (8,2), (12,1) and (12,4), on 6 development prompts.
2. Fit the five-parameter energy model (`energy_model.py`) and per-depth acceptance. Predict J/token on the 12-configuration grid.
3. **Abstain** (choose ordinary decoding) if the predicted best configuration is not admissible under the primary rule on the calibration prompts, or if the 95 % bootstrap CI of its predicted saving against ordinary decoding includes 0.
4. **Regret** = J/token of the chosen configuration / J/token of the sweep's admissible optimum − 1, measured on the sweep data. The calibration energy is reported separately, together with the break-even number of requests.
5. **Per device, the calibration's decision is committed to git before that device's sweep runs** (commit hash in the paper).
6. 7B (if access): the decision is predicted from the 1B T4 cost ratios scaled by model size and committed before the 7B sweep.

## 6. Statistics

- Prompts are the unit of analysis. Repeats are averaged within a prompt, and CIs come from a bootstrap over prompts (clustered; 10,000 resamples).
- **Equivalence:** TOST with bounds of ±3 % J/token, α = 0.05.
- **Difference:** paired sign-flip permutation test (10,000 permutations).
- **Holm correction** over the primary family: (i) fixed vs ordinary, (ii) each controller vs fixed, (iii) calibrate-then-decide vs the sweep optimum.
- Every null result is reported with its CI and the minimum detectable effect (MDE, 80 % power).
- Analyses not listed here are labelled **exploratory**.

## 7. Hypotheses and pre-written outcome text

The result tables fill the slots `{…}`. The wording for both outcomes is fixed now.

| # | Hypothesis and test | If confirmed | If not confirmed |
|---|---|---|---|
| H1 | The energy-optimal configuration differs across hardware classes (the admissible optimum is not the same on all devices, and the difference exceeds the selection-stability tie) | "The energy-optimal configuration depends on the hardware: {per-device optimum}. The cost model explains this by the ratio of draft to verify cost, {ratios}." | "One configuration, {config}, is optimal on all four classes. It is a portable default, and the cost model shows why the ratios {ratios} do not move the optimum." |
| H2 | Self-speculation saves energy on at least one device (Holm-adjusted test of fixed vs ordinary, CI below 1) | "Self-speculation saves {x} % (95 % CI {ci}) on {devices}." | "Under full accounting, self-speculation of a 1B model saves no energy on any of four hardware classes (best ratio {r}, CI {ci}; MDE {mde})." Calibrate-then-decide is then judged on correct abstention. |
| H3 | Calibrate-then-decide is within 2 % regret of the sweep optimum on ≥ 3 of 4 devices | "Within {regret} of the optimum on {n}/4 devices at {calib_energy} of the sweep's energy (break-even after {k} requests)." | "It fails on {devices} because {cause}. Regret {regret}; a calibration of {size} would have been needed." |
| H4 | No adaptive controller beats the frozen fixed configuration (TOST ±3 %) | "Equivalent within ±3 %; the headroom ceiling is {h} %." | (a) "{controller} saves {x} % (CI {ci}) including its probe cost", or (b) "Inconclusive at n = {n}; MDE = {mde}." |
| H5 | The T4 result "ordinary decoding wins" holds under all three admission rules | "The optimum changes sign across hardware." | "The apparent T4 flip came from the strict exactness filter. Under rule {rule} the winner is {config}." (admission-rule contribution) |
| H6 | FP32 removes the T4 mismatches (`exact_in_fp32` for all replayed pairs) | "Exactness costs {x} % energy on the T4 (FP32 vs FP16)." | "{n} mismatches persist in FP32, so the cause lies in the implementation. These rows are excluded, and the cause is reported." |
| H7 | The energy model fits each device (leave-one-prompt-out R² ≥ 0.9) and transfers (leave-one-device-out optimum within 2 % regret) | "Five parameters predict the optimum across hardware." | "The model fits per device only. Transfer fails with regret {regret}." |
| H8 | The measurement boundary changes the policy ranking (3050 and iGPU: GPU-only vs package vs battery) | "GPU-only measurement changes the ranking: {example}." | "Rankings are the same under all boundaries, so GPU-only measurement is adequate for this question." |
| H9 | (7B, if run) The pre-registered 7B decision is correct | "The prediction {decision} was confirmed." | "The prediction was wrong: {why}." / "Not run: no model access (limitation)." |
| H10 | The conclusions are the same per token, per request, and without capped runs | "Conclusions are unchanged under all three views." | "For {task}, the per-request view changes {conclusion}. It is reported as primary for that task." |

## 8. Abstract template

> Self-speculative decoding is usually evaluated by speed. We ask whether it saves **energy**, and on which hardware. We measure LayerSkip Llama-3.2-1B on four hardware classes (laptop GPU, datacentre GPU, integrated GPU, CPU) under three energy boundaries, with greedy-exact checks and pre-registered hypotheses. {H2 sentence}. {H1 sentence}. We propose *calibrate-then-decide*, a 90-second calibration that fits a five-parameter cost model and either picks a configuration or abstains; {H3 sentence}. Adaptive controllers {H4 sentence}, against a measured headroom of {h} %. We also show that the exactness admission rule {H5 sentence}. Code, data and the pre-registration are released.

## 9. Outputs

All numbers in the paper are produced by scripts from the JSON results in `results/review/final/` and checked by the number audit (Day 2). No number is typed in by hand.

## 10. Deviations

**D1 (Thursday 4 Dec 2026, evening): stop-boundary correction.**

*What we found.* We replayed the first T4 development sweep (K3, 52 mismatching pairs). Most mismatches were not speculative errors but a stopping artifact:

- Ordinary decoding checks task stop strings one token at a time. When a stop string spans two tokens (for example `Quest` then `ion:`), the first token is committed before the stop is seen and is never removed.
- Block decoders see both tokens in one step and cut before the whole stop string.

The two outputs then differ in length even though the token streams are identical. Only 12 of 52 pairs were genuine token disagreements, all FP16 near-ties that are exact in FP32. The other 40 were length differences (25 ended early, 15 ran late).

*Change.*

- Every decoder now truncates its final output at the stop boundary, computed from its own tokens (`stopping.final_tokens`).
- The repetition boundary is the earliest prefix that is already a loop.
- `exactness_margins.py` applies the pre-registered rule (FP32 margin at the first diverging reference position < 0.5) as written; a speculative output that runs past the end of the reference has no such position and is never counted as a near-tie. (An interim version also refused near-ties where the speculative output ended early; that label was not used by `phase0.py`, which always applied the margin rule, and it was reverted on 4 Dec before any decision depended on it.)
- The sweep stores the tokens of every mismatching request.

*Effect on the plan.*

- The development sweep, the margin replay and the Phase 0 freeze are re-run with the corrected code.
- Admission rules, thresholds and hypotheses are unchanged.
- The issue was found on development data only, before any held-out decision was taken.
- The earlier freeze (`d8_k1`) is withdrawn.

**D2 (Thursday 4 Dec 2026, evening): analysis-code corrections, no data changed.** After the T4 held-out run, three gaps between `review_analysis.py` and this plan were found and fixed before any interpretation: (i) the primary metric (§2, total energy / total tokens, idle subtracted) was not reported; the table showed per-request differences and a mean of per-prompt J/token ratios, which are now labelled secondary; (ii) the TOST bound was ±5 %, now ±3 % as in §6, with Holm correction over the primary family; (iii) `finish_reason` was not set by the decoders, so every request read "length"; cap hits are now taken from the recorded `hit_token_limit` flag.

**D3 (Thursday 4 Dec 2026, night): stop boundary keeps the straddling token; quality text cut at the stop string.** Scoring the T4 held-out HumanEval completions in Docker gave pass@1 = 0 for every policy. Cause: the D1 boundary cropped to whole tokens *before* the stop string, so a token holding both the last characters of the answer and the start of the stop string (for example `]` + newline before `\ndef`) was dropped, and every function lost its closing characters. Exactness was not affected (every decoder crops identically) and energy differs by at most one token per stopped request, but the stored completions were wrong. Change: the boundary now keeps a token that starts before the stop string (`stopping._tokens_covering_text_position`), and the completion used for scoring is the decoded text cut at the stop string (`stopping.visible_text`). The confirmatory T4 energy results stand; T4 HumanEval quality is taken from the E1 rerun, which uses the corrected code with identical prompts and settings. GSM8K scores are unaffected (the answer line ends before the stop string).

**E1–E3 (Thursday 4 Dec 2026, night): exploratory runs added after the T4 held-out results.** These are not confirmatory and do not replace any result above; each answers a question the held-out results raised. Script: `scripts/kaggle_explore.sh`; results in `results/review/t4_explore/` and `results/review/t4_7b/`.

- *E1, fair controller admission.* The confirmatory `main` run is repeated with one change: configurations admitted on the development sweep under the margin rule (all 12 on the T4) stay available to the controllers after a held-out mismatch, and their feedback is used (`run.py --admitted-configs`). This removes the asymmetry described below.
- *E2, token cap.* The T4 saving came from runs that hit the 256-token cap. Ordinary decoding, the frozen configuration and the calibrate-then-decide choice are re-measured on the same 60 held-out prompts with a 512-token cap (`baseline_selection.py --split test`, never used for selection).
- *E3, model size (H9).* LayerSkip Llama2-7B on the T4: the prediction was committed in `docs/prediction_7b.md` before the run; development sweep (8 configurations, strict rule, since an FP32 7B copy does not fit), then held-out check of the predicted and the swept configuration.

**E4 (Friday 5 Dec 2026): lean ordinary baseline.** E3 measured 7B ordinary decoding at 198 ms/token, against 41 ms for d4_k3: a ratio of 0.235, below what k = 3 self-speculation can reach. The clocks recorded with every request explain it: the T4 is power-capped at 70 W and its ordinary-decoding requests in E3 ran at a median 300 MHz, against 600–690 MHz for the speculative ones. The E3 7B ordinary measurement is therefore not used. The check (`diag_ordinary.py`, `scripts/kaggle_diag7b.sh`, results in `results/review/t4_diag/`) also found a software asymmetry: `engine.generate(depth=0)` pays per-cycle bookkeeping on every ordinary token and is 12–13 % slower than ordinary decoding through the model's own forward and cache (`native_greedy`) on the T4 1B, though not on the 7B. `model.generate` is as slow as the engine path on the 1B. From E4 on, the ordinary baseline is the lean loop (`baseline_selection.py --ordinary-impl hf`, stage `base` in `review_runs.ps1`); the confirmatory results stay as they are, and every device reports both baselines. Savings against the lean baseline are the conservative figures for the paper.

**Root causes of the weak and negative results (Friday 5 Dec 2026, analysis of existing data only).**

- *Small 1B saving.* A cost model with draft step = (d·layer + LM head)/full pass and ratio = (k·draft + 1)/(tokens per cycle) matches the measured ratios: T4 d4_k3 0.779 vs 0.724; iGPU d4_k3 0.733 vs 0.752; 7B d4_k3 0.536 vs 0.535. On Llama-3.2-1B the 128k-vocabulary LM head is 21 % of a full pass (Llama2-7B: 2 %), so a depth-4 draft step costs 0.41 of a pass, about half of it the head. Without the head the d4_k3 ideal would be about 0.56.
- *Acceptance falls with k* (d4: 0.81 at k = 1 to 0.57 at k = 4), and runs that hit the token cap (repetition loops) have the highest acceptance, which is why the 1B saving lives in capped runs.
- *CPU:* measured ratios sit about 0.2 above the ideal, because the CPU is compute-bound and verifying k + 1 tokens costs more than one pass.
- *Adaptive controller:* it ran ordinary decoding on all 120 E1 requests. Each speculative arm was executed once, on one request, and scored by that sample (d4_k3: 2.28 J/token on its one request against about 1.26 on average); the score adds a pessimistic noise term, so an arm with one bad sample is never tried again.
- *Bandits:* bandit and EXP3 pull ordinary 14–18 times while exploring over 60 prompts; the per-prompt oracle is only 11.6 % better than the fixed choice, and paid probes cost 5.7–6.5 J per request, so exploration cannot repay itself at this scale.

**E5 (exploratory, `scripts/kaggle_improve.sh`, results in `results/review/t4_improve/`): fixes for the root causes and two more models.** Decided before any of these runs:
1. *Reduced-vocabulary draft head* (`draft_vocab.py`, in the spirit of FR-Spec, Zhao et al., ACL 2025): drafts use only a token subset (all calibration-prompt tokens plus the lowest byte-level BPE ids); verification keeps the full head, so outputs are unchanged (tested). The subset size (8k/16k/32k) is chosen on calibration prompts for the frozen config and kept only if it beats the full head; then the held-out prompts are measured once against the lean ordinary baseline.
2. *Calibrated adaptive selector* (`run.py --selector-priors`): each arm starts from the development sweep's cost per token, counted as 3 pseudo-samples. The pre-registered controllers are unchanged.
3. *Model generality:* CodeLlama-7B LayerSkip (32k vocabulary, fp16) with the same sweep → freeze → held-out chain as E4, and Llama3-8B LayerSkip (128k vocabulary, int8 because 16 GB does not fit a T4), baseline check only. Expected from the cost model: CodeLlama-7B behaves like Llama2-7B; Llama3-8B sits between (head about 6.5 % of a pass), and the reduced head helps it less than the 1B.

**E5 additions (Friday 5 Dec 2026, afternoon, before run B).** (i) The held-out set for run B is enlarged to 200 prompts (`configs/review_heldout_large.json`: 100 GSM8K + 100 HumanEval, includes the original 60, disjoint from calibration), 2 repeats. (ii) A cost-model controller, `dX_kmK` (`engine._model_k`): each cycle it picks k ≤ K maximising expected committed tokens per unit cost from the request's own per-position acceptance (prior 0.6 with weight 4, each untried position borrowing the previous position's estimate; prior weight and borrowing were set on two calibration prompts, never held-out data) and the parameter-count draft cost; outputs are exact. (iii) Post-hoc analyses on existing data, labelled as such: cross-device transfer of acceptance (`transfer_check.py`), the controller learning bound (`controller_bound.py`) and a predict-then-verify decision rule (model's pick vs ordinary on the calibration prompts). Their prospective tests are the predictions in `docs/prediction_h7.md`, committed before the RTX and run-B results.

**Deviation D5 (5 Dec 2026, after run A): draft-vocabulary selection rule in run A.** Run A (Kaggle V7, commit 2d3d9aa) chose the draft vocabulary for the frozen config d4_k3 only among sizes with every output identical to the reference. d4_k3 with the **full** head already differs on two of the 12 calibration prompts (gsm8k-train-793, HumanEval/50; FP16 near-ties, the reason d4_k3 is admitted under the margin rule), and every reduced head differs on exactly those two and no others, so the rule rejected all sizes and printed "none". The rule was meant to protect exactness relative to the full head; it now admits a size that adds no mismatch beyond the full head's own (`kaggle_improve.sh`), which selects 8192 on the same run A data. Run B uses 8192 (`scripts/KAGGLE_DV`). d4_k2 is exact with every head size.

**Deviation D4 (Friday 5 Dec 2026): SentencePiece leading space.** The Llama 2 tokenizer drops the space of a leading "▁" piece when a completion is decoded on its own, so every 7B HumanEval completion lost one space of indentation and failed to parse (pass@1 0/30). `stopping.visible_text` now restores that space when the first token's piece starts with "▁" and decoding it alone dropped one space; the Llama 3 1B tokenizer is unaffected (checked). Stored 7B completions are rescored with `explore_analysis --sp-leading-space` (prepend one space unless the completion begins with a newline). 7B HumanEval pass@1 is then 3/30 for ordinary, d4_k3 and d8_k3 alike. Energy and token counts are unaffected.

**Known limitation of the controllers (reported, not changed).** `run.py` excludes a configuration from the adaptive controllers after any greedy mismatch, i.e. under the strict rule, while the frozen fixed baseline was admitted under the margin rule (§3). On the T4 this excluded 7 of 12 configurations, including the frozen `d4_k3`, during the run, so `adaptive`, `thompson` and `exp3` mostly ran ordinary decoding. The controller-vs-fixed comparison is therefore reported together with this asymmetry. It is reported in the paper as an example of how a stopping artifact can masquerade as an exactness failure.

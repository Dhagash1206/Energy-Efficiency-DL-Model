# Final plan: from "review fixes" to a method paper with measured novelty

Builds on `master_plan.md` (review points R1–R6, run order). This file adds three things:
1. **Problems found** in our own pipeline that a careful reviewer would find next (§1). Some of them change how today's T4 result should be read.
2. **Where we stand against prior work**, checked on 4 Dec 2026 (§2). Two of our earlier novelty claims are weaker than we thought; one gap is clearly open.
3. **The new centrepiece and supporting contributions**, each with how it works, how to make it stronger, and what decides success (§3–§4).

Nothing here is implemented yet. Sections 6–7 give the order and the decision points.

---

## 1. Problems found (fix or disclose before any claim)

| # | Problem | Why it matters | Fix |
|---|---|---|---|
| **P1** | **Selection by elimination.** `select_best_fixed_baseline` keeps only configs with **zero** greedy mismatches over all sweep prompts (`all_greedy_match`). On the T4, six configs had at least one mismatch and were dropped before energy was compared. | "Ordinary decoding wins on the T4" may mean "the energy winners were filtered out", not "speculation costs more energy". This is the single most important check. | Report J/token for **all** 13 configs, including filtered ones. Re-select under three exactness rules (§3.2). Only claim a sign flip if it survives all three. |
| **P2** | **Mismatch source unknown.** It could be FP16 rounding that depends on tensor shape (verifying k+1 positions at once vs 1), or a bug (stop criteria, KV-cache handling, task stops). | A bug would invalidate rows; rounding would be a finding. The odd pattern (k=1 and k=3 fail, k=2 passes) needs explaining. | For each mismatch: first-divergence position, top-2 logit margin of the reference at that position (rounding gives tiny margins), same prompts on the 3050, and an FP32 rerun on the T4. |
| **P3** | **Micro-calibration disagrees with the sweep** (predicted a d4 config, sweep froze d0_k0). | Probably P1 again: the calibration may not apply the exactness filter. | Score the calibration with and without the filter; report both. |
| **P4** | **Selection uncertainty is not reported.** The frozen config comes from 16 prompts; a near-tie can pick either winner. | The frozen baseline is the reference for every comparison. | **Selection stability**: bootstrap the 16 sweep prompts 1,000 times and report how often each config wins. Freeze only if one config wins ≥ 60 %; otherwise report the tie. |
| **P5** | **Many comparisons** (13+ policies × 2 GPUs × 3 metrics). | Some "significant" result will appear by chance. | Holm correction on the family of primary comparisons fixed in the analysis plan; everything else is labelled exploratory. |
| **P6** | **Energy model validated only within one device** (leave-one-prompt-out). | A cross-hardware claim needs cross-hardware validation. | Leave-one-**device**-out: fit on N−1 devices plus that device's 90-s calibration; predict the held-out device's full sweep. |
| **P7** | **Unequal protocols**: 2 repeats on the 3050 vs 1 on the T4, and different idle conditions. | Differences between GPUs could be protocol differences. | Same repeats, same prompt list, same windows on every device. A device-protocol table goes in the appendix. |
| **P8** | **Kaggle "Latest Container Image"** changes over time; T4 is passively cooled (50–55 °C at idle). | Reruns may not reproduce; throttling can bias later stages. | Pin the image (Kaggle setting "Pin to original environment") for the reruns; log clocks and temperature per request (already done) and test for drift across the run (energy vs request index). |
| **P9** | **Pre-registration after seeing T4 data.** | A reviewer will ask. | Disclose in the paper: the T4 sweep was seen before the analysis plan; the 3050 final run, the third device and the 7B run are the confirmatory data. |
| **P10** | **Weak base model** (1B LayerSkip; low accuracy). | Readers question whether short or degenerate outputs drive energy per token. | Length-matched comparison (energy per committed token and per request, capped runs excluded), plus the 7B run as a stronger model. |

---

## 2. Prior-work check (4 Dec 2026), and what it does to our claims

| Topic | Closest prior work | What they do | What is left for us |
|---|---|---|---|
| Energy of speculative decoding | Dutta et al., EACL Findings 2026 (arXiv 2602.09113); Fernandez et al. 2504.17674; SpecDec 2203.16487 (P100) | Measure energy of fixed SD methods with separate draft models, mostly one datacentre GPU (A5000). Show that walltime speedup ≠ energy saving. | **Self-speculation** (LayerSkip), **laptop and datacentre GPUs**, **adaptive controllers under full accounting**, and a **deploy-time decision rule**. Open. |
| Hardware-dependent optimal SD config | SpecSearch (arXiv 2611.22296); roofline / analytical speedup models (2402.01528, Modal's spec-dec roofline) | Optimal config depends on the GPU; cost models for **speedup**, fitted with profiling. | Our model targets **energy** and includes an **abstain option** (do not speculate). The sign flip of energy saving across hardware classes is not reported there. Must cite SpecSearch and frame N1 as energy, not speed. |
| FP16/BF16 greedy divergence in SD verification | Vega-Fafnir (2611.27554); "Greedy decoding is not precision-invariant" (2609.26621); batch-SD correctness (2510.22876); LLM-42 (2601.17768) | Rounding in verification changes greedy text; margin gates and deterministic replay restore exactness. | **N2 as "we discovered FP16 divergence" is not novel.** What remains: (a) how the exactness filter **changes the energy winner** (P1), and (b) the **energy price of exactness** (§3.3). |
| Self-speculation, latency | LayerSkip, Draft&Verify, S3D, SpecEE (laptop 4060, tokens/s), ICML 2026 characterisation of self-speculative methods | Speed and accuracy; no joules. | Energy-per-token measurement of self-speculation on laptop GPUs is still a gap. |
| Adaptive draft controllers | BanditSpec, EESD, TapOut, SpecDec++ | Optimise speed or throughput; no energy accounting. | Controllers judged under full energy accounting, with an oracle ceiling. |

**Consequence:** the strongest original contribution is **a deploy-time, energy-objective decision method with an abstain option, validated across hardware classes**. That becomes the centrepiece. The FP16 story is kept, but reframed around what it does to energy conclusions.

---

## 3. Centrepiece and supporting contributions

### 3.1 M1 (centrepiece): *Calibrate, then decide*: deploy-time choice of whether and how to self-speculate

**How it works**
1. On a new device, run a **90-second calibration**: 6 design configs (d0_k0, d4_k1, d4_k3, d8_k2, d12_k1, d12_k4) × 6 prompts per task (`micro_calibrate.py`, already built).
2. Fit the five-parameter energy model (full-pass, draft-pass, extra verified position, prefill, constant) from those runs, and estimate acceptance α per depth and task.
3. Predict J/token for every (d, k) and pick the minimum, **including "do not speculate"**. Output: the config, its predicted saving, and a confidence interval (from bootstrapping calibration prompts). If the CI of the best speculative config overlaps ordinary decoding, **abstain** (choose d0_k0): speculation is not worth the risk on this device.
4. Optional per-task rule: different config per task if the model predicts different optima (GSM8K vs code vs summarisation).

**Made stronger by three upgrades**
- **Sequential early stopping:** stop calibrating as soon as the decision is clear (the CI of the best config's saving excludes zero or is inside ±1 %). Report the calibration energy actually spent. A "decide in 30 s on easy devices, 90 s on hard ones" result is attractive.
- **Transfer prior:** use cost ratios fitted on previously seen devices as a prior (simple shrinkage of the five coefficients towards the cross-device mean). Shows how many calibration requests a new device needs, with and without the prior.
- **Pre-registered prediction:** before running the 7B model and the third device, write the method's prediction (config and saving) into `analysis_plan.md` and commit it. Then measure. A prediction made before measurement and confirmed after is the strongest evidence a methods paper can show.

**Compared against**
- the full 15-minute sweep (reference);
- the cross-fitted oracle (ceiling);
- UCB, Thompson, EXP3, dynamic_k, DEL, contextual and probe selectors (online controllers that pay exploration energy);
- "always d4_k2" (a sensible fixed default from the literature).

**Success metric:** **energy regret** (J per request above the sweep-optimal config), *including* the calibration energy amortised over N requests. Report the break-even N where calibration pays for itself.

**Decides success:** across ≥ 4 devices and both model sizes, calibrate-then-decide reaches within 2 % of the sweep optimum with ≤ 10 % of its energy cost, and beats every online controller in total regret.

### 3.2 M2: exactness-aware selection (answers P1, reframes N2)

**How it works:** define three admission rules for a config:
- (a) **strict**: zero token mismatches (current);
- (b) **margin-explained**: mismatches allowed only where the reference's top-2 logit margin is below ε (a rounding tie, not an error);
- (c) **task-equivalent**: allowed if task accuracy and length distribution are statistically unchanged.

Select the energy winner under each rule on each device.

**Novel angle:** an energy study's winner can depend on its correctness filter. We report how often the winner changes and by how much, so other benchmarks can state their rule.

**Made stronger by:** the margin analysis (P2) gives a mechanistic explanation; FP32 reruns test whether the divergence disappears.

### 3.3 M3: the energy price of exactness

**How it works:** measure J/token for restoring bit-exact greedy output on the T4. Options: FP32 verification, or re-verifying low-margin positions with the ordinary single-token path (a margin gate in the spirit of Vega-Fafnir). Compare with the FP16 saving.

**Result type:** "exactness costs X % energy, which is larger or smaller than the speculation saving". A direct trade-off nobody has priced in joules.

**Cost:** about 1 h on the T4; the margin gate is ~60 lines in `engine.py`.

### 3.4 M4: fastest ≠ greenest, with CIs

For each device, the latency-optimal and energy-optimal configs, with bootstrap CIs on both. Data already collected in every sweep. If they differ on at least one device, that answers "why measure energy at all?".

### 3.5 M5: per-request gate without probes

A zero-probe rule from prompt features (task, prompt length, few-shot count) that chooses speculate or not per request. Evaluated against the per-dataset and per-prompt oracles from `headroom.py`, with decision energy counted. Shows whether the residual headroom (N3) is reachable without probing.

### 3.6 M6: does model size flip the decision? (pre-registered)

Before the 7B/8B INT8 run, the cost model predicts whether speculation pays for the larger model on the T4. A larger model is more memory-bound, so the expected answer is "more likely to pay". Commit the prediction, then run the reduced sweep. Either outcome is informative; a confirmed prediction is strong.

### 3.7 M7: practical translation

Convert J per 1,000 tokens into gCO₂e (grid intensity for the region) and into energy cost per million tokens for both device classes. Low novelty, high readability; one table.

Kept from earlier plans: N3 headroom bound + theory, N5 measurement boundary on battery, N6 fair controller comparison, DVFS and quantisation as secondary studies.

---

## 4. Contribution list (as it should read in §1 of the paper)

1. **Calibrate-then-decide**: a 30–90 s on-device calibration with an energy cost model that decides whether and how to self-speculate, including abstaining; validated across laptop and datacentre GPUs and two model sizes, with pre-registered predictions.
2. **Hardware dependence of the energy saving**, robust to the correctness filter: on one GPU class speculation saves energy, on another it does not (if confirmed under all three rules), explained by fitted cost ratios.
3. **Adaptation headroom**: a cross-fitted oracle ceiling and evidence that published-style controllers do not reach it under complete accounting.
4. **Exactness and energy**: how admission rules change energy winners, and the energy price of restoring bit-exactness.
5. **Measurement protocol and artifact**: greedy-exact checks, task stops, CPU/GPU/battery boundaries, idle subtraction, repeats, selection stability, pre-registered analysis; released code + data with a DOI.

---

## 5. Paper changes beyond experiments

- **Title idea:** "Should Your GPU Speculate? Calibrate-then-Decide for Energy-Efficient Self-Speculative Decoding".
- **Structure:**
  1. Introduction (the decision problem)
  2. Background and related work (§2 table)
  3. Method (cost model, calibration, abstain rule)
  4. Measurement protocol
  5. Results: hardware dependence → calibrate-then-decide vs sweep vs controllers → headroom → exactness → boundary
  6. Threats to validity (P1–P10)
  7. Conclusion
- **Threats-to-validity section** built from §1 of this file; reviewers respond well to problems stated before they find them.
- **Artifact:** tag the commit, archive code + JSON results on Zenodo for a DOI, and add a one-command reproduction script per device.
- **Numbers from JSON only:** a script fills the tables; no hand-typed numbers.

---

## 6. Order of work

| Phase | What | Where | Time |
|---|---|---|---|
| **0. Verify before believing** | P1 + P2 + P3 analyses on the T4 sweep JSON (all-config energies, three admission rules, margins, selection stability) | CPU, here | 0.5 day of code |
| **1. Fix and freeze** | Selection-stability + admission-rule code; `analysis_plan.md` with pre-registered predictions (M1 on the third device, M6 on 7B); commit and record the hash | here | 0.5 day |
| **2. GPU runs** | Kaggle: main rerun (fix `5bfbf7a`), FP32 + margin-gate run (M3), 7B INT8 reduced sweep (M6). 3050: final sweep, micro, main, headroom, boundary. Teammates: probe + sweep + micro (≥ 2 extra devices if possible) | Kaggle, 3050, teammates | 2–3 days of wall time |
| **3. Method evaluation** | Calibrate-then-decide regret vs sweep, oracle and controllers; leave-one-device-out; sequential stopping; transfer prior | CPU, here | 1 day |
| **4. Write** | New intro and method sections, threats to validity, figures, rebuttal letter | team | 2 days |

**Decision points:**
- **After Phase 0:** if the T4 sign flip disappears under rules (b)/(c), contribution 2 becomes "the apparent flip was a filter artifact". That is still publishable as part of M2, and M1 stays the centrepiece.
- **After Phase 2:** if fewer than 4 devices are available, validate M1 on 3 and state it.

---

## 7. Honest rating

| Version | Journal readiness | Fits |
|---|---|---|
| Reviewed paper | 2–3 / 10 | rejected |
| `master_plan.md` done | 6–7 / 10 | IEEE Access, Sustainable Computing: Informatics and Systems |
| **This plan done, M1 validated on ≥ 4 devices with a confirmed pre-registered prediction** | **7–8 / 10** | the above plus Journal of Systems Architecture, Future Generation Computer Systems; reach: IEEE Transactions on Sustainable Computing |

Not a top ML venue: a 1B/7B study on consumer and entry datacentre GPUs, with a modest method. The contribution is careful, actionable and measured, and that is what these journals publish.

---

## Sources checked
- [Dutta et al., Benchmarking the Energy Savings with Speculative Decoding Strategies (EACL Findings 2026)](https://aclanthology.org/2026.findings-eacl.249), [arXiv 2602.09113](https://arxiv.org/abs/2602.09113)
- [Energy Considerations of LLM Inference and Efficiency Optimizations, arXiv 2504.17674](https://arxiv.org/html/2504.17674v1)
- [SpecDec, arXiv 2203.16487](https://arxiv.org/pdf/2203.16487)
- [SpecSearch: Towards Hardware-Aware Efficient Speculative Decoding, arXiv 2611.22296](https://arxiv.org/pdf/2611.22296)
- [Analytical speedup model, arXiv 2402.01528](https://arxiv.org/html/2402.01528v1); [Modal spec-dec roofline](https://modal.com/llm-almanac/spec-dec-roofline?view=speedup)
- [Vega-Fafnir: rounding noise in speculative verification, arXiv 2611.27554](https://arxiv.org/pdf/2611.27554)
- [Greedy Decoding Is Not Precision-Invariant, arXiv 2609.26621](https://arxiv.org/pdf/2609.26621)
- [Batch Speculative Decoding Done Right, arXiv 2510.22876](https://arxiv.org/pdf/2510.22876)
- [LLM-42, arXiv 2601.17768](https://www.arxiv.org/pdf/2601.17768)
- [Lossless but Not Free: SD on consumer hardware, arXiv 2607.17283](https://arxiv.org/pdf/2607.17283)
- [LayerSkip, arXiv 2404.16710](https://www.arxiv.org/pdf/2404.16710); [S3D, arXiv 2405.20314](https://arxiv.org/html/2405.20314v1); [SpecEE, arXiv 2504.08850](https://arxiv.org/pdf/2504.08850v1.pdf); [Characterizing self-speculative decoding approaches (ICML 2026)](https://icml.cc/virtual/2026/75121)

Read EESD, BanditSpec, SpecSearch and Dutta et al. in full before writing any "first" claim.

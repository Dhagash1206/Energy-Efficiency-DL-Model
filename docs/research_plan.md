# Research plan: from "does it save energy?" to "when, why, and how to make it save energy"

Written Friday 5 Dec 2026, before any of the runs below. Submission is Saturday 6 Dec (two_day_plan.md),
so every loop below has a time box; anything that does not fit goes to "limitations and future work".
Heavy measurements on the laptop run only at night; Kaggle runs can go by day.

## 1. Research question and claim we want to be able to make

**RQ.** When does early-exit self-speculative decoding (LayerSkip) reduce the energy per generated token,
and can a short on-device calibration predict that before deployment?

**Target claim (to be earned, not assumed).** A three-term cost model (draft depth incl. LM head, acceptance
curve, device verification cost) explains the measured saving on every device and model we test; it tells
us *why* the 1B saves little (LM head), *why* the CPU saves nothing (compute-bound verification) and *why*
adaptive control loses (exploration cost > headroom). Using it, (a) a reduced-vocabulary draft head
recovers part of the lost 1B saving with exact outputs, and (b) calibrate-then-decide picks a configuration,
or correctly abstains, with low regret.

If the fixes fail, the paper is still a sound **audit with a validated explanation** — a negative result
with a mechanism is publishable; a negative result without one is what the review criticised.

## 2. Problems (from the review and from our own data)

| # | Problem | Evidence | Status |
|---|---|---|---|
| P1 | Held-out set is small (60 prompts) | 1B CI half-width about ±0.055 | open |
| P2 | Adaptive ≤ fixed is null/negative | E1: adaptive 1.143; ran ordinary on 120/120 requests | cause found |
| P3 | Overhead/measured ratios do not match expectations | 7B ratio below the k=3 bound (power-cap clocks); 1B small saving | cause found |
| P4 | One model, one GPU, two tasks | — | partly fixed (T4, iGPU, CPU, 7B; teammates pending) |
| P5 | Low accuracy, runs hitting max_tokens | GSM8K 5/30, HumanEval 2/30; 1B saving lives in capped runs | open |
| P6 | GPU-only energy, no repeats, no thermal/idle control | idle subtraction and clocks added; repeats still 1 on held-out | partly fixed |
| P7 | `decide.py` strict vs freeze margin rule | iGPU abstained although both rules point to d4_k2 | disclose |

## 3. Hypotheses, tests, and what we do if each fails

Each hypothesis has a pass threshold fixed **now**. "Rework" is tried once inside the time box; if it still
fails, the failure is reported with its mechanism.

### H1 — The cost model explains the measured ratios (core of the paper)
- **Model.** ratio = (k·c_draft + c_verify(k)) / (tokens per cycle), with c_draft = (d·layer + head)/pass and
  c_verify(k) = 1 on memory-bound devices.
- **Test.** Predict every config on every device/model from parameters + measured acceptance; compare with
  measured J/token ratio. Data: existing sweeps (T4 1B, iGPU, CPU, 7B) + new (CodeLlama-7B, Llama3-8B).
- **Pass.** Mean absolute error ≤ 0.05 and rank correlation ≥ 0.8 per device.
- **If it fails.** (a) CPU: fit c_verify(k) = 1 + β·k from the 90-s micro-calibration (compute-bound term);
  (b) T4: add a clock term (ordinary runs slower under the 70 W cap) using the logged clocks;
  (c) still failing → report where the model breaks and use it only qualitatively.

### H2 — The LM head is the 1B bottleneck, and a reduced draft vocabulary removes most of it
- **Prediction (from H1).** At 16k ids the head share falls from 21 % to about 3 %; the speculative cycle
  cost for d4_k3 falls from about 2.23 to 1.69 passes, i.e. **about 20–24 % less energy per token for the
  speculative path**, if acceptance is unchanged.
- **Test.** I1 (Kaggle T4, calibration prompts): d4_k2/d4_k3/d8_k3 × {full, 32k, 16k, 8k}; exact outputs,
  acceptance, J/token. Plus the same diagnostic on the iGPU and CPU tonight (10 min each).
- **Pass.** ≥ 10 % lower J/token than the full-head config, acceptance drop ≤ 2 points, 100 % exact.
- **If it fails.**
  - Acceptance drops → build the subset from token frequencies of a larger corpus (calibration outputs +
    GSM8K/HumanEval training text), retry 32k.
  - No speed gain although acceptance holds → the head matmul is not the limiting cost on that device
    (launch-bound small kernels). Time the head alone (micro-benchmark) to confirm; try the CUDA-graph drafter.
  - Works on T4 but not CPU → consistent with H1 (CPU verify-bound); report as device dependence.

### H3 — With the reduced head the 1B saving survives outside capped runs
- **Test.** I2 on the enlarged held-out set (see P1 below), lean ordinary baseline, chosen subset size.
- **Pass.** Ratio without capped runs < 0.95, CI excluding 1 (Holm-corrected).
- **If it fails.** Conclusion: on a 1B model, self-speculation saves energy only in long/looping generations;
  state the boundary condition and quantify it (saving vs output length). This answers P5 honestly.

### H4 — Adaptive control fails because of exploration cost, not because adaptivity is useless
- **Predictions.** (a) With calibrated priors the adaptive selector is equivalent to fixed (TOST ±3 %);
  (b) no online controller can beat fixed by more than headroom − probe cost: 11.6 % oracle headroom vs
  5.7–6.5 J/request probe cost → break-even only after N requests (compute N from the data).
- **Test.** I3 (controllers with `--selector-priors`), plus the break-even calculation from existing E1 data.
- **Pass.** (a) TOST equivalence or better; (b) measured controllers fall inside the bound.
- **If it fails.** Try a per-prompt normalised cost (cost relative to the prompt's predicted ordinary cost,
  which removes the prompt-length noise that misled the selector) or a task-level context selector; if
  still worse, report "a calibrated fixed choice is sufficient at this headroom" with the bound as the reason.

### H5 — The findings generalise across models
- **Predictions (written before running).** CodeLlama-7B (32k vocab, head about 2 %): ratio ≤ 0.75 like
  Llama2-7B; Llama3-8B (128k, head about 6.5 %): between the 1B and the 7B; reduced head helps the 8B
  less than the 1B. Calibrate-then-decide regret ≤ 2 % on CodeLlama-7B.
- **Test.** I4 (CodeLlama-7B sweep → freeze → held-out), I5 (Llama3-8B int8 diagnostic).
- **If it fails.** Check whether the miss is acceptance (model-specific early-exit quality) or cost
  (int8 kernels change the cost structure) — the second is a confound to report, not a model failure.

### H6 — The decision rule transfers across devices
- **Test.** Existing CPU (abstain, regret 0.4 %), iGPU, T4 + teammates' RTX 3050/4050 + CodeLlama.
- **Pass.** Regret ≤ 2 % or correct abstention on every device.
- **If it fails.** Report per-device; apply the margin rule consistently in `decide.py` as a disclosed
  post-hoc analysis (P7), never replacing the committed decisions.

## 4. Fixing the measurement criticisms (needed for every hypothesis above)

- **P1, sample size.** Enlarge the held-out set from 60 to about 200 prompts (100 GSM8K + 100 HumanEval,
  disjoint from calibration). Expected CI half-width about ±0.03. Cost on the T4: about 25 min per 3 configs.
- **P6, repeats and noise.** 2 repeats per held-out prompt with randomised config order (already supported);
  report idle-subtracted *and* total energy; log clocks and temperature per request and give a sensitivity
  analysis excluding throttled requests; CPU-package energy as a second meter on the laptop GPUs.
- **P5, accuracy.** Exactness is the claim (outputs are token-identical), so accuracy is a property of the
  base model. Show it with a stronger model (CodeLlama-7B on HumanEval), report capped-run share per
  configuration, and give every energy result with and without capped runs.
- **P3, power cap.** Report the clock of every request; never compare runs at different clocks without saying so.

## 5. Schedule with decision gates

| When | Where | What | Gate |
|---|---|---|---|
| Fri day | laptop (light) | Done: root causes, `draft_vocab.py`, selector priors, tests. Add: enlarged held-out config, H1 cost-model script on existing data, break-even calculation (H4b) | H1 on existing data passes? If not, rework terms before new runs |
| Fri day | Kaggle run A (about 45 min) | I1 (H2) + head micro-benchmark | **Gate A:** H2 pass → choose subset size; fail → one rework, then run B with or without it |
| Fri night | laptop | iGPU fair/cap/base, CPU base (as planned) + `diag_ordinary --draft-vocab` on iGPU and CPU | — |
| Fri night | Kaggle run B (about 3 h) | Enlarged held-out with 2 repeats (H3), controllers with priors (H4), CodeLlama-7B (H5), Llama3-8B int8 | — |
| Sat morning | laptop | Analysis: H1–H6 verdicts, cross-device, figures, HumanEval scoring (Docker) | **Gate B:** any failed hypothesis gets one time-boxed rework only if the fix is analysis-only; otherwise reported |
| Sat | — | Paper rewrite around the cost model; number audit; rebuttal letter mapping P1–P7 | Submit |

## 6. Paper shape this leads to

1. Problem: energy claims for self-speculation are hardware- and model-dependent and often untested.
2. Method: cost model + calibrate-then-decide + exactness under a stated admission rule.
3. Results: (i) model explains measured ratios across 4–6 device/model points; (ii) LM-head bottleneck and
   its fix; (iii) when it saves (7B-class, GPU) and when it does not (CPU, short 1B outputs); (iv) why
   adaptive control loses (bound), with the calibrated variant.
4. Threats to validity: power-capped clocks, int8 confound, sample size, base-model accuracy, disclosed deviations D1–D4.

## 7. Rules that keep it honest

- Thresholds and predictions above are fixed before the runs; changes are logged as deviations.
- Confirmatory results (V4) are never overwritten; everything new is labelled exploratory (E5) unless pre-registered here.
- Every number in the paper traces to a committed JSON file.

# Novelty plan: from "careful measurement" to "a result others will cite"

Status: plan only. Builds on `docs/review_response.md` (fixes the 6 review points) and `docs/journal_plan.md` (bandit baselines, oracle headroom, energy model, all built on `review_fixes`).

## 0. Where the novelty stands and what is still missing

| Already have (after `review_fixes`) | Why a reviewer could still say "incremental" |
|---|---|
| Speculation saves ~20% GPU energy | Already shown by Dutta et al. 2026 and Fernandez et al. 2025 |
| Adaptive controllers don't beat a tuned fixed config | Could be "your setup / your controllers" |
| Oracle headroom ceiling | Empirical only; no explanation of *why* it is small |
| Energy model with break-even acceptance | Fitted per device; does it transfer, and is it useful? |
| One laptop GPU, one 1B model | Generality |

The plan below adds **four new contributions**, each answering one of those objections. They are ranked by novelty per hour of work. Tier A fits in the 2-day window. Tier B fits if a teammate's GPU is free. Tier C goes in "Future work" or a follow-up paper.

---

## Tier A: high novelty, fits in 2 days

### A1. A theory of adaptation headroom (no GPU time)
**Question.** Why is the oracle headroom small, and can we predict it before running any controller?

**Idea.** With the energy model, J/token for config (d,k) on a prompt with acceptance α is
`e(d,k,α) = (c_d·k·d/L + c_v + c_p·k) / τ(α,k)`, with `τ(α,k) = (1−α^{k+1})/(1−α)`.
- A fixed config minimises `E_α[e(d,k,α)]`.
- The per-prompt oracle minimises inside the expectation: `E_α[min_{d,k} e(d,k,α)]`.
- **Headroom = E[e(fixed*)] − E[min e]**. This is a function of only (i) the cost ratios `c_d/c_v` and `c_p/c_v` and (ii) the **spread of α across prompts**.

**Result to derive.** A short proposition with a second-order (delta-method) bound: headroom ≈ ½·Var(α)·(curvature gap between the best arms). It is zero if α doesn't vary across prompts, and small when the cost curves of the top arms are nearly parallel. That is the memory-bound laptop case, where extra verified positions are almost free (`c_p/c_v ≈ 0`).

**Validation.** Measure per-prompt α distributions (already in rows: `accepted_drafts`, `cycles`). Compute the predicted headroom by Monte-Carlo over the empirical α distribution and compare it with the measured cross-fitted oracle from `headroom.py`. If they agree, the paper explains its own negative result.

**Why novel.** Adaptive speculation papers assume there is something to adapt to. None quantifies, ex ante, how much an oracle could gain as a function of acceptance variance and hardware cost ratios.

**Work.** New `headroom_theory.py` (~120 lines): takes the energy-model JSON plus per-prompt α and returns predicted headroom with a bootstrap CI. One appendix page for the derivation. About 4 h.

**Figure.** Predicted vs measured headroom (3050, and T4 if available). Plus a heat-map of predicted headroom over (Var α, c_d/c_v), with our hardware marked as a point.

### A2. "Measure for 60 seconds, don't sweep": zero-sweep configuration prediction
**Question.** Can a deployer skip the 13-config sweep (it cost 4,620 J and ~80 s for us, and scales with grid size) and still pick the best config?

**Idea.** The energy model needs only 5 cost coefficients plus α per depth. Estimate them from a **micro-calibration**:
- cost coefficients from ~20 short requests across 3 configs (ordinary, d4_k1, d12_k3), chosen to vary the features;
- α per depth from the draft-vs-target agreement observed in those same requests. Each verify pass already reveals acceptance at every depth ≤ L through observer exits; the code has observer hooks.

Then predict the best config and compare it with the sweep winner.

**Metrics.**
- **Calibration energy** (J) vs full-sweep energy.
- **Regret:** energy/token of the predicted config minus the sweep-best, on held-out prompts.
- **Break-even horizon:** after how many requests does micro-calibration beat "just use ordinary" or "just use d4_k3 default"?

**Why novel.** It turns the energy model from an explanation into a **tool**: hardware-aware config selection at near-zero tuning cost. It also answers "how do you tune on new hardware" for the generalisation claim.

**Work.** `micro_calibrate.py` (~150 lines) reusing `run.run_one` and `energy_model.fit`. It needs about 5 minutes of GPU time per device, and it runs on the T4 as well. About 4 h.

**Figure.** Bar chart of tuning energy (full sweep vs micro-calibration) with regret on a second axis, one group per device.

### A3. The measurement boundary changes the answer: GPU board vs CPU package vs whole laptop
**Question.** Does the ranking of decoding policies change with *what* you meter?

**Idea.** Three nested boundaries on the same runs:
1. GPU board (NVML), already measured.
2. CPU package (Windows EMI), already wired (`--cpu-energy-source emi`).
3. **Whole laptop on battery:** read `BatteryStatus.RemainingCapacity` (mWh) from Windows WMI (`root\wmi`, class `BatteryStatus`) before and after a long block of requests per policy. Resolution is ~1 mWh (3.6 J), so run **5-minute blocks per policy**, unplugged, screen at fixed brightness. This is wall-equivalent energy with no extra hardware.

**Result.** The saving from speculation and the gap between policies, per boundary. Hypothesis: savings shrink as the boundary widens, because constant platform power is paid per second. Faster policies still win, and the **adaptive-vs-fixed gap may change sign** for policies whose overhead is CPU-side (bandit bookkeeping, Python decisions).

**Why novel.** Energy papers on speculative decoding use one boundary (usually GPU). Showing that conclusions depend on the boundary, with a battery-based whole-system measurement anyone can reproduce on a laptop, is a methodological contribution.

**Work.**
- `battery_meter.py` (~80 lines, PowerShell `Get-CimInstance -Namespace root\wmi -ClassName BatteryStatus` via `subprocess`, or the `wmi` package).
- New `--block-seconds` mode in a small `boundary_study.py` that loops one policy over the prompt set until the time is up, recording GPU, CPU and battery deltas.
- GPU time: 6 policies × 5 min × 2 orders ≈ 1 h on battery. Start at ≥ 90% charge; stop below 40%. Batteries behave non-linearly near empty.
- About 3 h code + 1 h run.

**Figure.** Grouped bars: saving vs ordinary for fixed / adaptive / DEL at the three boundaries, with CIs.

### A4. Energy-optimal ≠ latency-optimal (with repeats) (no new GPU time)
**Question.** Is the fastest speculation config also the most energy-efficient?

**Evidence so far.** In the old sweep, `d4_k2` was fastest (0.0197 s/tok) and `d4_k1` used the least energy (1.164 J/tok). The gap was 0.24%, which is within noise. The new 3-repeat sweep can settle it.

**Analysis.** Pareto front in (latency/token, energy/token) with repeat error bars. Add a scalarised objective `E + λ·latency`: at which λ does the chosen config switch? With power from the energy model (P = E/latency), explain the switch: longer drafts raise average power more than they cut time.

**Why it adds value.** It directly answers the "FLOPs/latency ≠ energy" thread. If confirmed, it's a crisp practical message: "tune for joules, not seconds". If not confirmed, report it as a non-difference. It's still informative and costs nothing.

**Work.** A plot script over `p4_sweep.json`, about 1 h.

---

## Tier B: if a GPU is free on Day 2

### B1. Joint DVFS × speculation: does the optimal config shift with GPU clock?
**Question.** Speculation and frequency scaling both trade time for energy. Are they complementary or redundant?

**Method.**
- Lock the graphics clock to 3 levels (`--gpu-clock-mhz`, e.g. max, ~70%, ~50%; needs an Administrator shell, and some laptop drivers refuse `-lgc`).
- If locking is refused, use `--gpu-power-limit-w`.
- If that is also refused, use Windows power modes (Best performance / Balanced / Best power efficiency) as a coarse knob and record the actual clocks via NVML.
- Run the reduced sweep (ordinary + d4_k1/k2/k3 + d8_k1 + d12_k3; 16 prompts × 2 repeats) at each level.

**Hypothesis.** At lower clocks, compute gets relatively more expensive vs memory, so `c_p/c_v` rises and the energy model predicts the optimum moves to shorter drafts or ordinary. Test that the model, refit per clock, predicts the shift.

**Why novel.** No prior work studies speculation-config selection jointly with DVFS on consumer GPUs. If the optimum shifts, that is a concrete reason adaptation could matter, across power states rather than across prompts. This is a positive spin on the negative result.

**Work.** A loop in `review_runs.ps1` (new stage `dvfs`), ~1.5 h GPU, 2 h analysis.

**Figure.** Optimal config and its saving vs clock level, measured vs predicted.

### B2. Speculation on top of quantisation (INT4/INT8)
**Question.** Does early-exit speculation still save energy when the model is already quantised, as most laptop deployments are?

**Method.** `--quantize int8` and `int4` (bitsandbytes; check it installs on Windows first). Reduced sweep + fixed vs ordinary on 30 prompts. Greedy exactness is checked against the quantised reference.

**Hypothesis.** Quantisation shrinks weight-memory traffic, so `c_v` falls and the relative draft cost changes. The model predicts whether speculation's saving grows or shrinks.

**Why it adds value.** Practitioners ask exactly this. It is also a third "hardware regime" that tests the energy model.

**Work.** ~1.5 h GPU. Risk: bitsandbytes on Windows can be fragile. If so, run it on the Kaggle T4 under Linux instead.

### B3. Team-laptop fleet: multi-device study at no cost
**Question.** Do the findings hold across consumer hardware?

**Method.** Each of the 4 team members runs `micro_calibrate.py` + the reduced held-out benchmark (20 prompts, 1 repeat, ~40 min) on their own laptop.
- NVIDIA laptops: NVML.
- Intel Arc / Core Ultra laptop (this one): PyTorch XPU build, `--device xpu`, energy = EMI CPU package (which includes the iGPU on Core Ultra), FP32 or BF16 depending on support. This is a different vendor and a different energy boundary.
- Plus the Kaggle T4.

**Result.** 3–5 devices in one table. For each: fitted cost ratios, predicted vs measured best config, and the fixed-vs-ordinary saving. Fit **one cross-device model** where only the ratios differ.

**Why novel.** Real heterogeneity at zero cost, and it directly answers review comment 4. "Across 5 consumer devices from 2 vendors" reads very differently from "one RTX 3050".

**Work.** Mostly people-time, ~1 h each in parallel. Code risk: the XPU path needs testing (FP16 is rejected on non-CUDA in `resolve_dtype`; allow BF16/FP32 for XPU).

---

## Tier C: future work or a follow-up paper (state it, don't do it now)
- **C1. A controller that adapts to power state, not prompts.** Choose the config from the DVFS level or battery state using the energy model (follows from B1). That is a new, positive method paper.
- **C2. Batch size > 1 / serving load.** Speculation's benefit is expected to vanish as batching makes decoding compute-bound. The energy model's `c_p/c_v` term captures this. Needs batched verification code (not in `run.py`).
- **C3. 7B / 8B LayerSkip on a 16 GB GPU** (prepared via `LAYERSKIP_MODEL`; do it if HF access arrives).
- **C4. Learned acceptance predictor** from prompt embeddings: the per-dataset oracle shows whether task identity carries signal; if it does, a learned selector is worth building.
- **C5. Energy trace dataset release:** every per-request record (energy, latency, cycles, acceptance, temperature, device) as a public benchmark for energy-aware decoding research.

---

## 1. Resulting contribution list (journal version)

1. **Measured adaptation headroom and a theory that predicts it** (oracle + A1): small headroom is explained by acceptance variance and hardware cost ratios.
2. **A transferable energy model with break-even acceptance**, validated across devices (energy model + B3).
3. **Zero-sweep, 60-second hardware-aware configuration** with measured regret and tuning-energy savings (A2).
4. **Fair evaluation of published-style adaptive controllers under full energy accounting** (UCB / Thompson / EXP3 / dynamic-k / DEL), with no controller exceeding the oracle-bounded headroom.
5. **Boundary-dependence of conclusions:** GPU vs CPU vs whole laptop on battery (A3), plus energy-optimal ≠ latency-optimal (A4).
6. *(Tier B)* **Speculation × DVFS × quantisation interactions**, predicted by the same model.

These five or six points are what reviewers will see as novel. The measurement protocol becomes supporting infrastructure rather than the headline.

## 2. Paper structure (journal, ~14–16 pages)
1. Introduction: the "does adaptation pay?" question, the contributions above.
2. Background & related work: speculation, self-speculation, adaptive controllers (BanditSpec, TapOut, EESD, SpecDec++), energy studies (Dutta, Fernandez), measurement boundaries.
3. Measurement methodology: boundaries (A3), exactness, stopping contract, statistics.
4. **Energy model and headroom theory** (model, break-even, A1 proposition).
5. Experimental setup: devices (B3), model(s), tasks, policies.
6. Results:
   - 6.1 fixed config sweep + energy ≠ latency (A4)
   - 6.2 model validation and transfer
   - 6.3 controllers vs oracle headroom (headline figure)
   - 6.4 predicted vs measured headroom (A1)
   - 6.5 zero-sweep calibration (A2)
   - 6.6 boundary study (A3)
   - 6.7 DVFS/quantisation (B1/B2 if done)
7. Discussion: when adaptation *would* pay (regimes from the model), deployment guidance.
8. Threats to validity, limitations.
9. Conclusion and artifact statement (C5).

## 3. Who does what (4 people, 2 days)

| Person | Day 1 | Day 2 |
|---|---|---|
| RTX 3050 owner | probe → sweep → main run (journal_plan §3) | boundary study on battery (A3) → DVFS/power-mode sweep (B1) if time |
| Teammate 2 | Kaggle T4: sweep + main + micro-calibration | INT8/INT4 on T4 (B2); 7B if access |
| Teammate 3 (code) | `headroom_theory.py` (A1), `micro_calibrate.py` (A2), `battery_meter.py` + `boundary_study.py` (A3), XPU dtype fix (B3) | run analyses on incoming results; figures 3–7 |
| Teammate 4 (writing) | Related work, Intro with new contributions, methodology §3–4 incl. A1 derivation | Results text from the tables, Discussion, rebuttal letter |
| Everyone | — | 40-min fleet run on own laptop (B3) |

Code order for Teammate 3 (each piece is independent and testable on synthetic data like the existing tests):
1. A1 `headroom_theory.py` (no GPU, needed for Day-2 analysis)
2. A2 `micro_calibrate.py` (must exist before the T4/fleet runs)
3. A3 battery boundary (must exist before Day-2 battery run)
4. B3 XPU dtype fix
5. A4 plotting

## 4. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Energy model fits poorly on real data (LOPO R² < 0.8) | Add a per-depth intercept or power×latency term. If still poor, drop A1/A2 claims to "qualitative" and lean on the oracle + boundary results. |
| A1 prediction disagrees with measured headroom | Report both; the disagreement points to non-i.i.d. acceptance within a request (a finding in itself). |
| `nvidia-smi -lgc` refused on the laptop | Power-limit, then Windows power modes; report actual NVML clocks. |
| Battery readings too coarse | Lengthen blocks to 10 min, fewer policies (ordinary / fixed / adaptive / DEL). |
| bitsandbytes fails on Windows | Run B2 on the Kaggle T4. |
| No GPU time left | Tier A1, A2 (on existing sweep data), A4 need little or no new GPU time; the paper still has contributions 1–4. |

## 5. Novelty check before submission
- Read EESD, BanditSpec, TapOut, Dutta et al., Fernandez et al. fully; confirm none reports (a) an oracle headroom in joules, (b) a fitted per-pass energy model with break-even acceptance, (c) a battery-boundary comparison.
- Search Google Scholar for "speculative decoding DVFS", "speculative decoding energy model", "adaptive speculative decoding energy". Adjust "first" claims to "to our knowledge" with citations.

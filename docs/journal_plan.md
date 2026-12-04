# Journal upgrade plan: 2 days (today + tomorrow)

Builds on `docs/review_response.md` (which fixes the six review comments). This file covers what turns the work from a course paper into a journal paper.

## 1. The new story (one sentence)

> **On a memory-bound laptop GPU, adaptive control of self-speculative decoding has almost no energy headroom to win back. We measure that ceiling with an oracle, explain it with a fitted analytical energy model, and show that published bandit controllers (UCB, Thompson, EXP3) and a DEL port do not exceed a development-tuned fixed configuration once every joule of decision and probing is counted.**

Before, the paper said "our adaptive controller lost". Now it says why no controller of this kind can win much, and when one could (break-even acceptance from the model). Reviewers can't wave that away as "your controller was weak".

### Contributions (rewrite §1 with these)
1. **Energy headroom bound.** A per-prompt oracle (cross-fitted to remove the winner's curse) caps what any configuration selector can save over a tuned fixed config. *New: no prior speculative-decoding controller paper reports this ceiling in joules.*
2. **Analytical energy model.** Five fitted per-pass costs (full pass, draft pass, extra verified position, prefill, constant) plus the acceptance rate predict J/token for any (depth, draft length). Validated by leave-one-prompt-out R², rank correlation, and prediction on held-out prompts. Outputs break-even acceptance per config: this is the "when would adaptation pay?" result.
3. **Fair comparison with published controllers under full energy accounting.** UCB (BanditSpec-style), Thompson sampling (EESD-style), EXP3 (BanditSpec EXP3Spec), in-request dynamic draft length, the DEL port, a contextual selector, and our probe-based selector, all against the frozen fixed config on identical prompts.
4. **Measurement protocol.** Greedy-exact outputs, the committed-token stopping contract, CPU+GPU energy over the same window, 1 s measurement windows, thermal logging, prompt-clustered and permutation statistics, and TOST. Released as code (already built).
5. **Two hardware points** (RTX 3050 Laptop + T4) and **two model sizes** if the 7B run finishes.

## 2. What was built (branch `review_fixes`)

| New piece | File | What it gives the paper |
|---|---|---|
| Thompson sampling and EXP3 bandits | `selector.py` (`ThompsonBandit`, `Exp3Bandit`) | Published-style baselines; `bandit` (existing LCB/UCB) = BanditSpec UCBSpec analogue |
| `dynamic_k` policy | `run.py --published-baselines` | In-request draft-length adaptation (SpecDec++/TapOut-style heuristic) at the frozen depth |
| Held-out oracle arms | `run.py --headroom-arms` | Every fixed config on each held-out prompt |
| Oracle headroom | `headroom.py` | global / per-dataset / per-prompt / **cross-fitted** oracle, with prompt-bootstrap CIs |
| Analytical energy model | `energy_model.py` | coefficients, LOPO R², Spearman, break-even α, predicted best config |
| Per-request sweep records | `baseline_selection.py` | dev-set oracle and model fit at **zero extra GPU time** |
| Tests | `tests/test_energy_model_headroom.py`, `test_run.py` | model recovers synthetic ground truth (R² 0.99, correct optimum); end-to-end run with all new policies |

Check on synthetic data: the naive per-prompt oracle claimed +7% while the cross-fitted oracle was −2%. Always report the cross-fitted one.

## 3. Schedule

### Day 1 (today)
| Time | Machine | Command / task | Output |
|---|---|---|---|
| now | any | check out `review_fixes`; `pip install -r requirements.txt` (run everything from the repo root) | — |
| +15 min | RTX 3050 | `scripts\review_runs.ps1 -Stage probe` (counters + dataset cache) | `cpu_probe.json` |
| +20 min → +1 h | RTX 3050 | `-Stage sweep -Tag final` (13 configs × 16 prompts × 3 repeats) | `p4_sweep.json`, frozen config |
| +1 h → +4 h | RTX 3050 | `-Stage main -Tag final` (60 prompts × 2 repeats × 13 policies) | `p5_live.json` |
| overnight | RTX 3050 | `-Stage headroom -Tag final` (20 prompts × 2 × 12 arms) | `headroom_run.json` |
| in parallel | Kaggle/Colab T4 | §4 commands (1B sweep + main; then 7B if HF access is approved) | second hardware point |
| in parallel | writer | rewrite Intro + Related Work (§5 below) | draft |

### Day 2 (tomorrow)
| Time | Task |
|---|---|
| morning | `-Stage analyze -Tag final` on each result folder; copy tables from `review_stats.md`, `headroom_dev.md`, `headroom_heldout.md`, `energy_model.md`, `p6_controller.md` |
| midday | figures (see §6); fill numbers into the abstract/results; decide wording by outcome (§7) |
| afternoon | Threats/limitations, reproducibility appendix, rebuttal letter |
| evening | number cross-check against JSON; freeze `results/review/final/` |

GPU budget on the RTX 3050 is about 4–5 h for sweep + main, plus about 1 h for headroom. If time is short, run `-Repeats 1` on main (still 60 clusters) and skip headroom: the dev-set oracle from the sweep still supports contribution 1.

## 4. Second hardware / bigger model (Kaggle or Colab, Linux, T4 16 GB)

```bash
git clone -b review_fixes <repo-url> && cd Energy-Efficiency-DL-Model
pip install -r requirements.txt && huggingface-cli login   # token with LayerSkip access
python -c "from hardware_aware_selective_feedback.run import source_file; source_file('gsm8k','train'); source_file('gsm8k','test'); source_file('humaneval')"
OUT=hardware_aware_selective_feedback/results/review/t4
python -m hardware_aware_selective_feedback.baseline_selection --split-config configs/review_heldout.json --device cuda --precision fp16 --tokens 256 --repeats 2 --task-stops --min-measure-seconds 1.0 --output-frozen $OUT/frozen.json --output-report $OUT/p4_sweep.json
python -m hardware_aware_selective_feedback.run --split-config configs/review_heldout.json --device cuda --precision fp16 --tokens 256 --repeats 1 --task-stops --task-quality --min-measure-seconds 1.0 --idle-seconds 2 --controller-study --published-baselines --include-del --frozen-baseline $OUT/frozen.json --output $OUT/p5_live.json
# 7B (needs ~14 GB): use 32 layers in the model fit
export LAYERSKIP_MODEL=facebook/layerskip-llama2-7B
python -m hardware_aware_selective_feedback.baseline_selection ... --depths 4 8 16 --lengths 1 2 3 --repeats 1 --output-frozen $OUT/frozen7b.json --output-report $OUT/p4_sweep_7b.json
python -m hardware_aware_selective_feedback.energy_model $OUT/p4_sweep_7b.json --layers 32 --output $OUT/energy_model_7b.json
```
HumanEval scoring needs Docker, which Kaggle doesn't have. Energy numbers don't depend on scoring, because outputs are greedy-identical. Report accuracy from the 3050 run only.

Key cross-hardware test: **fit the energy model on the 3050 and on the T4 separately, then compare the coefficient ratios** (draft/full pass, extra position/full pass). If the optimum shifts in the direction the model predicts, that is a strong, general result.

## 5. Related work to add (read these before claiming anything is "first")
- **Adaptive speculation controllers:** BanditSpec (arXiv 2505.15141: UCBSpec/EXP3Spec), TapOut (2511.02017: bandit over draft stopping), EESD (2406.03853: early-exit drafter + Thompson sampling for draft length), SpecDec++ / DISCO (dynamic draft length), SP²ec (2610.18735), KnapSpec (2602.20217).
- **Self-speculation:** LayerSkip, DEL, Draft&Verify / SWIFT (layer skipping).
- **Energy of speculative decoding and inference:** Dutta et al. (arXiv 2602.09113, EACL Findings 2026), Fernandez et al. (2504.17674), Energy-Conscious LLM Decoding (2502.11723), the original SpecDec P100 energy measurement (2203.16487).
- **Positioning paragraph:** prior controllers optimise speed or throughput and report no energy. Prior energy studies measure fixed methods and evaluate no controllers. We sit at the intersection and add a headroom bound and a predictive model.

## 6. Figures for the journal version
1. Pipeline (existing Fig. 1, updated with the CPU counter and oracle).
2. Sweep: J/token vs latency for all 13 configs with **error bars across repeats** (replaces Fig. 2).
3. **Headroom bar chart:** ordinary, frozen fixed, per-dataset oracle, cross-fitted per-prompt oracle, and every adaptive policy, as % saving vs fixed with CIs. This is the headline figure.
4. **Energy model:** predicted vs measured J/token scatter (3050 and T4), y = x line, R² in legend.
5. **Break-even map:** draft length k on x, required acceptance α on y, one line per depth, measured α marked. It shows visually why d4/k1–2 win.
6. Forest plot of paired differences (existing Fig. 5, now 60 clusters, TOST margin drawn).
7. Host-power sensitivity: saving vs P_host (0–45 W) for fixed-vs-ordinary and adaptive-vs-fixed.

## 7. Wording by outcome (decide on Day 2, do not pre-write conclusions)
| Result | What to write |
|---|---|
| cross-fitted oracle headroom CI includes 0 or is < ~3% | "Configuration selection has ≤ X% energy headroom over the tuned fixed configuration on this platform; no evaluated controller approaches it." |
| oracle headroom is large but controllers miss it | Even better for novelty: "a ceiling of X% exists, but controllers recover only Y%, and their probing costs Z J". Discuss what feature would be needed (the per-dataset oracle shows whether task type alone suffices). |
| any adaptive policy significantly beats fixed | Report it plainly: it becomes the recommended method, and the paper's claim becomes "under full accounting, only <policy> pays for itself". |
| energy model LOPO R² ≥ 0.9 and predicts the measured optimum | "A five-parameter model predicts the optimal configuration from acceptance rates alone." |
| model is poor on the T4 | Report it as a limitation; keep it as a 3050-specific explanatory model. |

## 8. Target venues (realistic, fast review)
- **Sustainable Computing: Informatics and Systems** (Elsevier): energy-focused, good fit.
- **IEEE Access**: fast, accepts careful empirical studies.
- **Journal of Systems Architecture** / **Future Generation Computer Systems**: if the T4 + 7B results land.
- Workshop in parallel: an efficient-NLP or green-AI workshop at ACL/EMNLP/NeurIPS.

## 9. Do not
- Claim "first" without reading EESD and Dutta et al. fully.
- Report the naive per-prompt oracle as the ceiling (use cross-fitted).
- Mix runs with and without `--task-stops` in one table.
- Change the frozen configuration after looking at held-out results.

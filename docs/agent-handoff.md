# Coding-agent handoff: publication build

## Current state: review response (Friday 5 Dec 2026, morning). Read this first.

The sections below this one describe the earlier publication build. The current work is the response to the professor's review. It follows [two_day_plan.md](two_day_plan.md) and the pre-registration [analysis_plan.md](analysis_plan.md). Branch: `review_fixes`. Commits are authored as Jaykvankar only, with no co-author or "Generated with" lines.

### Runs in progress or waiting

| Device | Who | Status | Command | Results land in |
|---|---|---|---|---|
| Tesla T4 (Kaggle notebook `jayvankar/notebookddd0afa5b6`) | Kaggle | **Done** (Version 4, 22 of 22 stages; committed in db97e91) | One `%%bash` cell: clone `review_fixes`, then `CODE_DIR=/kaggle/working/repo bash scripts/kaggle_k2k3.sh` | `hardware_aware_selective_feedback/results/review/t4/` (old-stop-boundary files in `run1_old_stop_boundary/`) |
| Tesla T4, exploratory (same notebook) | Kaggle | **Done** (Version 5, E1–E3, all stages OK) | Same cell; `scripts/KAGGLE_JOB` names the job (`explore` → `scripts/kaggle_explore.sh`) | `results/review/t4_explore/`, `results/review/t4_7b/`, logs in `t4_explore_logs/` |
| Tesla T4, lean-baseline check (same notebook) | Kaggle | **Done** (Version 6, E4, all stages OK) | `scripts/KAGGLE_JOB` = `diag7b` → `scripts/kaggle_diag7b.sh` | `results/review/t4_diag/`, logs in `t4_diag_logs/` |
| Tesla T4, fixes and more models (same notebook) | Kaggle | **Ready, not queued** (needs Jay's go-ahead; I4/I5 also need access to `facebook/layerskip-codellama-7B` and `facebook/layerskip-llama3-8B` on the HF account) | `scripts/KAGGLE_JOB` = `improve` → `scripts/kaggle_improve.sh` (about 2.5 h) | `results/review/t4_improve/`, zip `results_improve.zip` |
| Intel Core Ultra CPU (this laptop) | Jay | **Done** (sweep abstained 3a66b1a; base, dv 6 Dec 04:17, every stage OK) | – | `results/review/final_cpu/` |
| Intel Arc iGPU (this laptop) | Jay | **Done** (fair, cap, base 6 Dec 03:34; dv failed on the form-feed bug, rerun 07:55 OK) | – | `results/review/final_xpu/` |
| RTX 3050 Laptop | Teammate 1 | Final run, start Fri 5 Dec evening | [teammate_runbook.md](teammate_runbook.md): one command `review_runs.ps1 -Stage team @T` with `$T = @{ Tag = "rtx3050"; Label = "RTX 3050 Laptop" }` (pre-flight checks, all stages + dv + headroom, resumable, battery boundary after unplugging) | `team_results_rtx3050.zip` -> `results/review/rtx3050/` (includes `decision.bundle`, transcript) |
| RTX 4060 Laptop (planned as 4050) | Teammate 2 | **Done** 6 Dec 12:18-16:24, no battery part | Tag `rtx4060`. H7 prospective PASS (regret 0 %, MAE 0.027, Spearman 0.99); d4_k2 0.721 sweep, 0.846 held-out lean, 0.755 cap 512. The cap stage crashes in `baseline_selection.select_best_fixed_baseline` when no configuration is mismatch-free at 512 tokens (teammate patched locally, see `run_deviation.txt`); `-Quick` skips cap | `team_results_rtx4060.zip` -> `results/review/rtx4060/` |

Every device follows the same protocol: probe → micro (90-s calibration) → decide (decision committed to git **before** the sweep) → sweep → freeze (FP32 margin replay + Phase 0 under the margin rule) → main (held-out) → analyze. The CPU run has no main.

### What has to happen next

1. **Teammates:** one command, `-Stage team @T` (runbook step 4); it resumes after any stop and skips finished stages, so a teammate who ran the old `-Stage all` uses the same command. They send one zip. On arrival: unpack into `results/review/<tag>/`, then `python -m hardware_aware_selective_feedback.final_check --run` (H7 prospective check first, then pooled cost model, transfer, controller bound, cross-device).
2. **Jay, Friday night:** on this laptop, Administrator window, nothing else running: the iGPU `fair`, `cap`, `base` stages, then the CPU `base` stage (commands in the table above).
3. **Agent, when results arrive:** unpack each device; read `*_status.txt` / logs; rerun only failed stages (never overwrite a successful stage). Score HumanEval for every `cap512_heldout.json` and `heldout_lean.json` with `explore_analysis --docker-image python:3.12-slim`.
4. **Agent:** `python -m hardware_aware_selective_feedback.cross_device --device "Tesla T4=…/t4" --device "RTX 3050 Laptop=…/rtx3050" --device "RTX 4060 Laptop=…/rtx4060" --device "Intel Core Ultra CPU=…/final_cpu" --device "Intel Arc iGPU=…/final_xpu" --output …`; offline HumanEval scoring (Docker, `quality.py`); figures (`journal_figures`); freeze everything in `results/review/final/`.
5. **Friday afternoon, team + agent:** fill the results and discussion from the pre-written outcome text in `analysis_plan.md` §7 (H1–H10); number audit (every number traced to a JSON file); rebuttal letter. Saturday is buffer and submission only.

### Facts the next agent must not lose

- **Deviation D1** (`analysis_plan.md` §10): the old greedy-exactness check kept a partial stop string in ordinary decoding but not in speculative decoding. 40 of the 52 T4 "mismatches" came from this; the other 12 were FP16 near-ties, all exact in FP32. Fixed in 59d242d; it must be disclosed in the paper. The earlier `d8_k1` freeze is withdrawn.
- **T4 held-out result (V4, confirmatory, `results/review/t4/review_stats.md`):** primary metric (dynamic J/token, total energy / total tokens) fixed d4_k3 vs ordinary = 0.869 (95 % CI 0.802–0.954, Holm p = 0.012), i.e. 13.1 % saving. Without capped runs it is 0.991 (0.943–1.042): the saving is length driven and almost all HumanEval (HumanEval 24 %, GSM8K 0 %). Adaptive, bandit, Thompson, EXP3 and DEL-style are worse than fixed (1.08–1.16); dynamic_k 0.978 is inconclusive. GSM8K accuracy 16.7 % for every policy. HumanEval pass@1 from V4 is invalid (0 % for all; deviation D3): take it from the E1 rerun.
- **T4 development and calibration (V4):** after the stop fix 12 mismatching pairs remain (two prompts), all FP32 near-ties and exact in FP32. Freeze: d4_k3 (bootstrap share 0.55, tie with d4_k2, reported). Calibrate-then-decide chose d4_k2, predicted saving 25.7 %, regret 0–0.4 %. FP32 costs +20 % (ordinary) and +36 % (best config) energy per token. Headroom: per-prompt oracle 11.6 % over the frozen fixed choice.
- **Deviation D2 and controller limitation** (`analysis_plan.md` §10): `review_analysis.py` now reports the pre-registered primary metric, TOST ±3 % and Holm, and reads cap hits from `hit_token_limit`. `run.py` drops configurations from the controllers under the strict rule (7 of 12 on the T4, including d4_k3); this is disclosed, not changed, so the laptop runs use the same code as the T4.
- **Deviation D3** (`analysis_plan.md` §10, commit b18a9a9): the D1 crop dropped a token that held both the answer's last characters and the start of the stop string, so HumanEval completions lost their closing characters (pass@1 0 %). The boundary now keeps that token and completions are cut by text (`stopping.visible_text`). Check: 10 held-out HumanEval tasks, ordinary greedy on CPU, 2/10 pass. The laptop runs tonight already use this code.
- **Exploratory runs E1–E3** (`analysis_plan.md` §10, `scripts/kaggle_explore.sh`): E1 repeats the T4 main run with controllers admitted under the margin rule (`run.py --admitted-configs`); E2 measures ordinary vs d4_k3 / d4_k2 on the held-out prompts with a 512-token cap (`baseline_selection.py --split test`, analysed by `explore_analysis.py`); E3 runs LayerSkip Llama2-7B (prediction d8_k3 committed in `docs/prediction_7b.md` before the run). The laptop runs keep the pre-registered strict rule in `main` and add the same two checks as stages `fair` (E1, `p5_fair.json`, `review_stats_fair.md`) and `cap` (E2, `cap512_heldout.json`, `cap512_analysis.md`), both part of `-Stage all`; teammates who started before these stages existed run them separately after `git pull --no-edit`.
- **E1 result (T4, `t4_explore/review_stats_margin.md`):** with every margin-admitted configuration available, no controller beats fixed: adaptive 1.143 (worse, Holm p 0.049), DEL-style 1.082 (worse), bandit 1.041, EXP3 1.052, Thompson 0.994 (inconclusive), dynamic_k 0.970 (nominal only). Fixed vs ordinary 0.877 (nominal, Holm p 0.057); without capped runs 1.003.
- **E2 result (T4, 512-token cap, `t4_explore/cap512_analysis_he.md`):** d4_k2 0.738 all runs, 0.918 (0.881–0.956) without capped runs; d4_k3 0.752 / 0.992 (inconclusive). GSM8K 2/30 and HumanEval 2/30 for all three policies. The 2/30 vs 5/30 GSM8K gap to `run.py` comes from slightly different prompt encoding (median 776 vs 786 tokens); scoring was checked answer by answer.
- **E3 / E4, 7B (H9):** E3's ordinary 7B requests ran at a median 300 MHz (T4 70 W cap) against 600–690 MHz for speculative ones, so the E3 ratios (0.235 sweep, 0.371 held-out) are not used. E4 rerun with the lean baseline (`t4_diag/phase0_7b_hf.md`, `heldout_7b_hf_analysis_he.md`): sweep winner d4_k3 (ratio 0.535), prediction d8_k3 0.572: regret 7.0 % (criterion "within 2 %" fails); held-out d8_k3 0.675 (0.641–0.714), d4_k3 0.652 (0.611–0.699), without capped runs 0.750 / 0.740 (criterion "held-out ratio < 1" passes). Ordinary still runs at lower clocks than speculation under the power cap (518 vs 645–915 MHz): report clocks with the 7B result. 7B quality (`heldout_7b_hf_analysis_he_d4.md`, deviation D4 applied): GSM8K 5/30 ordinary vs 4/30 speculative (greedy mismatches from FP16 near-ties), HumanEval 3/30 for all three.
- **Quality across all T4 1B controllers (E1, `t4_explore/quality_docker.md`):** GSM8K 5/30 and HumanEval 2/30 for every one of the 13 policies, ordinary included.
- **E4, 1B (`t4_diag/diag_1b.md`, `heldout_1b_hf_analysis_he.md`):** engine ordinary 19.7 ms/token, lean loop 17.4 (−12 %), `model.generate` 19.8. Against the lean baseline on the T4 held-out prompts: d4_k2 0.897 (0.850–0.960) all runs, 1.020 without capped runs; d4_k3 0.926 (inconclusive), 1.090 without capped runs (worse). So on the 1B the T4 saving exists only for runs that hit the cap; this must be stated plainly.
- **CPU (`final_cpu/phase0.md`):** reduced sweep (7 configs × 12 prompts, FP32, 128 tokens): best d4_k3 0.996 (0.908–1.096), d4_k1/d8_k1/d12_k3 worse (1.07–1.10); no mismatches. Committed decision abstained (d0_k0), regret 0.4 %; the calibration's own pick d4_k1 would have cost 7.6 %.
- **Arc iGPU (`final_xpu/`):** `.venv-xpu` loads only with `<venv>\Library\bin` and `<venv>\bin` on PATH (WinError 1920 otherwise; `review_runs.ps1` adds them, commit 958c1b1). Sweep: every speculative config has FP16 mismatches, all explained by FP32 near-ties; margin-rule winner d4_k2 0.748 (0.715–0.815), calibration predicted d4_k2 (regret 0 %), but the committed decision (strict rule inside `decide.py`) abstained. Held-out main (`review_stats.md`): fixed d4_k2 vs ordinary 0.866 (0.779–0.975, Holm p 0.075); controllers 1.11–1.15 vs fixed. Uses the engine ordinary path: `base` will give the lean-baseline figure.
- **Root causes and E5** (`analysis_plan.md` §10): the 1B LM head is 21 % of a pass (a cost model matches the measured ratios on T4, iGPU and 7B); acceptance falls with k; the adaptive selector scored each arm on one request and never retried it. New, exploratory and off by default: `draft_vocab.py` (reduced-vocabulary draft head, `--draft-vocab` in `diag_ordinary` and `baseline_selection`; exact, tested; CPU smoke: same tokens, same acceptance at 16k) and `run.py --selector-priors <p4_sweep.json>`. Kaggle job `scripts/kaggle_improve.sh` (I1–I5) measures them and adds CodeLlama-7B and Llama3-8B (int8).
- **Research plan v2** (`docs/research_plan.md`, progress log §1b): H1 cost model passes T4/iGPU/7B with zero parameters (`results/review/h1/`); CPU partly explained (`h1/cpu_investigation.md`); acceptance transfers across devices (`h1/transfer_check.md`); controller bound (`h1/controller_bound.md`); cost-model controller `dX_kmK`; predictions committed in `docs/prediction_h7.md` (check the RTX results against them **before** reading anything else from those runs). Kaggle run A (V7) done: 8k draft head cuts d4_k3 J/token 12.7 % and d4_k2 18.4 % on the T4 with acceptance unchanged and no new mismatch (research_plan §1b; deviation D5 explains why the job printed "none"); files in `results/review/t4_improve/` (`diag_1b_dv.*`, `runA_*`). Run B: V8 cancelled after 6 h in the queue; V9 ("Run B 8k draft head retry") started 5 Dec ~19:30: `scripts/KAGGLE_PART` = `B`, `scripts/KAGGLE_DV` = `8192`. Run B (V9) **done**, every stage OK; files in `t4_improve/` (logs `runB_*`), results in research_plan §1b; HumanEval pass@1 scored (`*_analysis_he.md`): equal for every policy (1B 6/100, CodeLlama 6/30 after the 6 Dec rescore without `--sp-leading-space`; the CodeLlama level looks too low, check its HumanEval prompt format). Run C (Kaggle V11 after V10 sat 43 min in the queue; `scripts/KAGGLE_JOB` = `margins`) **done**: every 1B held-out mismatch is an FP16 near-tie, exact in FP32 (`results/review/t4_margins/README.md`). Overnight 5-6 Dec on this laptop **done** (iGPU dv rerun 07:55); iGPU FP32 margin replay 6 Dec 09:12: all 14 iGPU held-out mismatches are FP16 near-ties, exact in FP32 (`final_xpu/margins_*.json`). If `import torch` in `.venv-xpu` fails with WinError 1920 on c10_xpu.dll, preload libmmd, ur_loader, ur_win_proxy_loader, sycl8, c10, c10_xpu from `.venv-xpu\Library\bin` and `torch\lib` with LoadLibraryExW first (or reboot); results in research_plan §1b. `review_runs.ps1` had form-feed characters in place of `\f` in the dv stage's paths (from 2d3d9aa): fixed in 1cb3961, so teammates must pull before the `team` stage. Added 5 Dec night: break-even law, head ablation (`h1/breakeven.md`), calibration payback (`h1/payback.md`); CPU clock logger (`scripts/cpu_clock_logger.ps1`, started by `review_runs.ps1` for cpu/xpu, writes `cpu_clock_<stage>.csv`; measurements now carry `t_start_unix`/`t_end_unix`); after a cpu/xpu stage run `python -m hardware_aware_selective_feedback.clock_log hardware_aware_selective_feedback/results/review/final_cpu` (or `final_xpu`) -> `clock_summary.md`.
- **Inconsistency to disclose:** `decide.py` excludes any configuration with a calibration mismatch (strict), while the freeze uses the margin rule. On the iGPU this made the pre-registered decision abstain although the margin rule and the calibration's prediction agree on d4_k2.
- **HumanEval for the exploratory sweeps:** `python -m hardware_aware_selective_feedback.explore_analysis <cap512_heldout|heldout_7b>.json --output <new>.json --docker-image python:3.12-slim` adds pass@1 per configuration (Docker Desktop must be running).
- **HumanEval scoring:** Docker Desktop on this laptop with `python:3.12-slim`; `python -m hardware_aware_selective_feedback.quality --report <p5>.json --output <new>.json --docker-image python:3.12-slim`.
- **DEL baseline** is our greedy-only port of Zarch et al. (COLM 2025), not the authors' code. The fidelity check (`scripts/del_fidelity.py`, `results/review/del_fidelity.json`, commit 8381fca) matches the released code: same greedy outputs, acceptance 0.690 vs 0.689, exit layer 3 in 82 % vs 86 % of rounds. In the paper, call it "a DEL-style controller (our implementation)".
- **Kaggle:** the notebook's main page shows only the last finished version; running versions appear under Your Work › Code › View Active Events. The in-app browser cannot download files; a person must download the zip.
- **This laptop:** `.venv-cpu` has torch 2.6.0 CPU, transformers 4.50.0, matplotlib; the 1B model and datasets are cached in `layerskip/cache/`; Hugging Face login is done. All 158 tests pass, and the whole Kaggle chain passes a local smoke run on a tiny model.
- **Progress report** for the team: <https://claude.ai/artifact/UNFsoBnqPHVFS9ET3idoP8>.

## Earlier publication build

Use this with Sol, Gemini, or another coding agent that can inspect this repository.
The prompts are model-independent; they do not depend on a particular model version.
The [research and implementation plan](publication-build-plan.md) explains the
evidence, proposed design, primary sources, and acceptance gates. The existing
[publication protocol](publication.md) documents implemented commands.

## Start here

Give the agent repository access and paste the master prompt below. Start with
**P0**, then **P1**. Do not request all eight phases in one implementation pass.
New filenames and interfaces in the plan are proposals until the agent implements
and verifies them; do not assume they are available commands.

```text
You are implementing the publication build plan in this repository.

Read applicable AGENTS.md instructions, docs/publication-build-plan.md,
docs/publication.md, README.md, and the relevant source/tests before editing.
Inspect git status and preserve existing uncommitted work and saved results.

Implement PHASE P0 only in this session. If P0 is already complete, verify its
evidence and report the next phase rather than repeating work.

The scientific objective is to establish credible task quality, then test whether
adaptive self-speculative decoding saves total GPU energy against a strong fixed
configuration selected on development data. Task accuracy, token agreement, and
software-test success are different metrics. Never substitute one for another.

The current FP16 pilot has 57/57 native-greedy matches, but every policy scored
0/2 GSM8K and 0/2 HumanEval. All held-out completions hit the 256-token limit.
Fixed depth 4 consumed less energy than adaptive in that pilot. These are small
development observations, not publication claims or proof that FP16 is defective.

Work one phase at a time. Preserve raw reports and use fresh output paths.
Do not change scorers, prompts, or stop rules based on final-test answers.
Do not train on inspected benchmark answers or repair generated code using tests.
Do not claim planned experiments ran. Keep historical and new protocols separate.

Implement the smallest coherent change satisfying this phase's acceptance gate.
Add meaningful tests for changed behavior, run relevant checks, and record exact
commands and outcomes. For model runs, measure memory and request cost on a tiny
development batch before proposing a larger schedule. Run one GPU job at a time.
Do not download larger checkpoints, start training, or run a full benchmark as
part of this initial phase. Keep the current experiment environment reproducible.

Create or update docs/build-progress.md with phase status, changed files, checks,
artifact paths, unresolved findings, and the next bounded task. It is a progress
ledger, not a place to mark plans complete without evidence.

Finish with: what changed; validation and limitations; the phase gate status;
and the exact next task. Do not commit or push unless separately requested.
```

## Phase-specific assignments

After the first session, replace the phase instruction in the master prompt with
one assignment below. Carry the same evidence and result-preservation rules forward.

| Phase | Assignment | Evidence needed before advancing |
|---|---|---|
| P0 | Add reproducibility manifests, source/dirty-tree attribution, and an explicit development/test exposure registry. Separate per-dataset IDs/counts from the current coupled loader. | Stable prompt IDs and hashes; complete runtime/model/data provenance; repeatable split selection; unique result paths |
| P1 | Implement pinned benchmark protocols, independent reference generation/scorer checks, and useful failure categories. | Per-item prompt/scorer parity on fixtures and saved samples; infrastructure errors separate from model failures |
| P2 | Implement one committed-output stopping contract for ordinary, speculative, and DEL paths. | EOS, multi-token boundaries, rejected draft stops, and accepted-block stops tested; tokens/text/cache consistent |
| P3 | Run a small full-depth development study using the verified protocol; expand only after inspecting failure causes. | Capability, truncation, repetition, precision, and checkpoint effects separated; explicit model-quality decision |
| P4 | Select the best fixed action on development data and freeze it; add a competitive upstream ordinary baseline and matched prior-work controls. | Same checkpoint/protocol/action information; no test-selected winner; tuning cost recorded |
| P5 | Add complete request cost accounting, cumulative online traces, fair setup-cost allocation, and uncertainty-aware break-even analysis. | Controller/probe/calibration overhead included or explicitly bounded; sensor units/scope verified; synthetic ledgers tested |
| P6 | Compare simple frozen, online no-probe, and online paid-probe selectors with matched information and acquisition budgets. | Separate executed/observer feedback estimators; no hidden future information; feedback gain survives its measured overhead |
| P7 | Freeze the final protocol, run the justified evaluation schedule, and generate the reproducibility/paper evidence bundle. | Prespecified comparisons and sample-size rationale; paired or stream-level uncertainty; all exclusions and negative results visible |

P3 is a decision gate, not a mandate to train. If the full-depth checkpoint is
unsuitable, use the plan's model-improvement branch. If P6 cannot beat the tuned
fixed baseline, report that result and retain fixed decoding as the practical choice.

## Prompt for the first evaluation implementation

Use after P0 is complete:

```text
Implement P1 from docs/publication-build-plan.md only.
Inspect run.py:load_prompts, engine.py:native_greedy, quality.py, and their tests.
Pin the reference harness revision and resolve its actual task configuration.
Do not mix the standard five-shot GSM8K task with a separate eight-shot CoT task.
For HumanEval, preserve one raw greedy completion per task and the declared
completion/stop protocol. Compare identical saved completions across evaluators.

Build fixtures for correct/incorrect/absent/multiple math answers and correct,
incorrect, syntax-error, timeout, and infrastructure-error code evaluations.
Keep generated code inside the existing isolated execution boundary.
Make provenance and per-item differences inspectable. Gold answers/tests must
not enter generation prompts, selector inputs, or output-repair logic.

Demonstrate scorer and prompt parity first. If model generation is needed, use
only a tiny registered development batch. Report any stopping differences as
P2 work rather than silently changing multiple protocols to get higher scores.
```

## Prompt for model-quality work

Use only after P1/P2 evidence is available:

```text
Execute P3's development diagnostics with the verified evaluation protocol.
First evaluate the current checkpoint at full depth. Diagnose wrong reasoning,
wrong function behavior, repetition, formatting, and truncation separately.
Compare precision within the same software stack. Record actual prompt lengths,
finish reasons, raw outputs, task scores, memory peaks, and measured runtime.

Recommend whether to retain the checkpoint, use a stronger existing exit-trained
model on suitable hardware, or conduct exit-aware adaptation. Separate a more
capable full-depth instruction model from a useful self-speculative target.
Do not assume ordinary LoRA preserves early-exit acceptance or that 4-GB VRAM
supports training merely because inference weights fit.

If training is warranted, prepare a bounded experiment specification before
execution: licensed data, contamination checks, teacher provenance if applicable,
memory/token budget, original/SFT/exit-aware controls, and evaluation gates.
No invented target score or speedup. Preserve unsuccessful conditions.
```

## Validation and progress contract

Existing repository checks, run from its root with the intended environment:

```powershell
python -B -m unittest discover -s hardware_aware_selective_feedback/tests -t . -v
python -B -m unittest prototype.tests.test_prototype -v
python -m ruff format --check .
python -m ruff check .
```

Use focused tests during implementation and the relevant full checks at a phase
boundary. Hardware tests require separately recorded evidence. A unit-test pass
does not certify GPU decoding equivalence or benchmark accuracy.

Each progress entry should contain:

1. Phase and status: proposed, in progress, passed, or unresolved.
2. Source revision plus working-tree attribution and relevant environment.
3. Changed behavior and files, including protocol/schema version changes.
4. Exact validation commands and observed outcomes, including failures/skips.
5. New artifact paths, experiment settings, and task exposure updates.
6. Acceptance criteria met and remaining gaps.
7. The next smallest task, with its inputs and expected outputs.

For a fresh agent session, paste:

```text
Read docs/agent-handoff.md, docs/publication-build-plan.md, and
docs/build-progress.md. Verify the latest phase evidence against the current
files and results. Continue only the next bounded task recorded in the ledger.
If the ledger is absent, start with P0. If evidence contradicts a completion
claim, document the discrepancy and fix that gate before advancing.
```

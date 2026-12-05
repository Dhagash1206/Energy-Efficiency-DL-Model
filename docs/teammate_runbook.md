# Laptop-GPU runbook (teammates): RTX 3050 and RTX 4050

Two teammates run the same protocol, one on an **RTX 3050 Laptop GPU** and one on an **RTX 4050 Laptop GPU**. The only difference is one settings line (table below). Total: about 8–11 h unattended tonight, then about 1 h on battery tomorrow morning. Start as early in the evening as you can. You only type the commands in this file.

| Your laptop | Your settings line (step 3) | Results folder |
|---|---|---|
| RTX 3050 Laptop | `$T = @{ Tag = "rtx3050"; Label = "RTX 3050 Laptop" }` | `hardware_aware_selective_feedback\results\review\rtx3050\` |
| RTX 4050 Laptop | `$T = @{ Tag = "rtx4050"; Label = "RTX 4050 Laptop" }` | `hardware_aware_selective_feedback\results\review\rtx4050\` |

## 0. Before you start (do this first; some steps take time)

1. **Hugging Face access.** Log in at huggingface.co, open `facebook/layerskip-llama3.2-1B` and request access if it does not say you have it. Approval can take a while, so do this now. Create a **read** token (Settings › Access Tokens).
2. **Software:** Windows 10/11, [Git](https://git-scm.com/download/win), Python **3.12** (the `py` launcher must work: `py -3.12 --version`), and a recent NVIDIA driver (`nvidia-smi` must work and show driver 551 or newer).
3. **Disk:** about 10 GB free (model 2.5 GB, PyTorch about 3 GB).

## 1. Get the code (5 min)

```powershell
git clone -b review_fixes https://github.com/Dhagash1206/Energy-Efficiency-DL-Model.git
cd Energy-Efficiency-DL-Model
git log --oneline -3
```
**Already cloned earlier?** Get the latest code instead (it fixes how HumanEval answers are scored and adds three checks):
```powershell
cd <path>\Energy-Efficiency-DL-Model
git pull --no-edit
git log --oneline | Select-String "lean-baseline stage"
```
The last command must print a line containing `Laptop runs: lean-baseline stage`. If it prints nothing, the pull did not work: ask before running anything. **If your run has already started (or finished) with older code, do not stop it:** let it finish, then do the pull above and run, one after the other (step 3 first, in an Administrator window):
```powershell
.\scripts\review_runs.ps1 -Stage fair @T
.\scripts\review_runs.ps1 -Stage cap @T
.\scripts\review_runs.ps1 -Stage base @T
```
Each one skips work that is already saved, so running one twice is harmless.

The run commits its pre-registered decision to your **local** copy (nothing is pushed), so git needs a name in this folder:
```powershell
git config user.name "Your Name"; git config user.email "you@example.com"
```

## 2. Environment (first time only, about 15 min)

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_cuda_3050.ps1
.\.venv\Scripts\Activate.ps1
huggingface-cli login
```
The setup script works for both GPUs (the file name is historical). Its last check must print `CUDA available: True` and your GPU name. At `huggingface-cli login`, paste your token (right-click) and answer `n` to "Add token as git credential".

## 3. Before each run (clean energy numbers)

- Charger **plugged in**. Windows power mode: **Best performance**. Sleep: **Never** when plugged in (Settings › System › Power).
- Close browsers, Discord, Teams, game launchers, OneDrive/Google Drive sync; pause Windows Update.
- Laptop on a hard surface, lid open, not touched during the run.
- Open PowerShell **as Administrator** (right-click › Run as administrator; needed for the CPU energy counter), then:

```powershell
cd <path>\Energy-Efficiency-DL-Model
.\.venv\Scripts\Activate.ps1
Set-ExecutionPolicy -Scope Process Bypass -Force
$T = @{ Tag = "rtx4050"; Label = "RTX 4050 Laptop" }    # RTX 3050 laptop: Tag = "rtx3050"; Label = "RTX 3050 Laptop"
```
Type the `$T` line for **your** laptop in every new PowerShell window. Every command below uses it (`@T`), so your results go to your own folder.

## 4. Tonight (about 6–9 h)

**Probe (1 min):**
```powershell
.\scripts\review_runs.ps1 -Stage probe @T
```
It must say NVML energy is available. "CPU package counter (EMI) available" is wanted too; if it says unavailable, the window is not Administrator.

**Main run (one command, leave it running):**
```powershell
.\scripts\review_runs.ps1 -Stage all @T
```
`all` runs, in order:
1. micro calibration (about 3 min);
2. **decide**: commits the predicted decision to git **before** the sweep (this is the pre-registration; it prints `Decision committed as <hash>`);
3. sweep: 13 configurations × 16 prompts × 3 repeats;
4. **freeze**: replays every exactness failure with an FP32 copy on the CPU, then freezes the fixed baseline under the pre-registered margin rule;
5. held-out main: 60 prompts × 2 repeats, with DEL and the published controllers;
6. analyses;
7. **fair**: the held-out run again, with the adaptive controllers allowed to use every configuration the freeze admitted (review point 2);
8. **cap**: ordinary vs the chosen configurations on the held-out prompts with a 512-token limit (review point 5);
9. **base**: ordinary decoding timed three ways (about 10 min), then ordinary vs the chosen configurations on the held-out prompts again, with ordinary decoding through the model's own leaner loop (about 30 min). This checks that the saving is not an artefact of a slow baseline.

If the window closes or something fails during steps 7–9, the earlier results are already saved: just run the missing step again, e.g. `.\scripts\review_runs.ps1 -Stage cap @T`.

**Then, still tonight (about 1 h):**
```powershell
.\scripts\review_runs.ps1 -Stage headroom @T
.\scripts\review_runs.ps1 -Stage analyze @T
```

## 5. Tomorrow morning: battery boundary (about 1 h)

**Unplug the charger first**, battery at least 90 %, same quiet conditions, Administrator PowerShell, step 3 again, then:
```powershell
.\scripts\review_runs.ps1 -Stage boundary @T
```

## 6. Send back

From the repo folder:
```powershell
nvidia-smi -q > nvidia_smi_q.txt
git log --oneline -5 > git_log.txt
git bundle create decision.bundle review_fixes ^origin/review_fixes
```
Send three things: a zip of your results folder (`results\review\rtx3050\` or `results\review\rtx4050\`), `nvidia_smi_q.txt` with `git_log.txt`, and `decision.bundle` (your local decision commit; it proves the decision was made before the sweep).

## If something goes wrong

| Symptom | What to do |
|---|---|
| `CUDA available: False` after setup | Update the NVIDIA driver, reboot, rerun the setup script |
| 401 / 403 / "gated repo" when the model downloads | Your Hugging Face access is not approved yet, or you are not logged in: `huggingface-cli login` |
| `git commit of the decision failed` | Run the `git config` line from step 1, then run `-Stage decide @T`, and continue with `-Stage sweep @T`, `freeze`, `main`, `analyze` one at a time |
| `CUDA out of memory` | Close every other program and rerun only the stage that failed |
| Any other error | Send the last 30 lines of the window and do **not** delete the results folder |

**Do not rerun a stage that succeeded.** If a stage must be repeated from scratch, ask first; you will then use a new tag, e.g. `$T.Tag = "rtx4050_retry"`.

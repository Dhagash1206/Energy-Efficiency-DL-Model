# Laptop-GPU runbook (teammates): RTX 3050 and RTX 4050 — one final run

Two teammates run the same protocol, one on an **RTX 3050 Laptop GPU** and one on an **RTX 4050 Laptop GPU**. This is the **final** run for the paper: **one command** collects everything, packs it into **one zip**, and in the morning runs the battery part by itself after you unplug the charger. About 10–12 h on the charger (start in the evening), then about 1 h on battery. You only type the commands in this file.

| Your laptop | Your settings line (step 3) | File you send back |
|---|---|---|
| RTX 3050 Laptop | `$T = @{ Tag = "rtx3050"; Label = "RTX 3050 Laptop" }` | `team_results_rtx3050.zip` |
| RTX 4050 Laptop | `$T = @{ Tag = "rtx4050"; Label = "RTX 4050 Laptop" }` | `team_results_rtx4050.zip` |

## 0. Before you start (do this first; some steps take time)

1. **Hugging Face access.** Log in at huggingface.co, open `facebook/layerskip-llama3.2-1B` and request access if it does not say you have it. Approval can take a while, so do this now. Create a **read** token (Settings › Access Tokens).
2. **Software:** Windows 10/11, [Git](https://git-scm.com/download/win), Python **3.12** (the `py` launcher must work: `py -3.12 --version`), and a recent NVIDIA driver (`nvidia-smi` must work and show driver 551 or newer).
3. **Disk:** about 10 GB free (model 2.5 GB, PyTorch about 3 GB).

## 1. Get the code (5 min)

New:
```powershell
git clone -b review_fixes https://github.com/Dhagash1206/Energy-Efficiency-DL-Model.git
cd Energy-Efficiency-DL-Model
```
**Already cloned earlier** (even if you already ran part of the old protocol):
```powershell
cd <path>\Energy-Efficiency-DL-Model
git pull --no-edit
```
Then check you have the final version; this must print one line:
```powershell
git log --oneline | Select-String "one-command final run"
```
If it prints nothing, the pull did not work: ask before running anything.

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

## 3. Before the run (clean energy numbers)

- Charger **plugged in**, battery charged. Windows power mode: **Best performance**. Sleep: **Never** when plugged in (Settings › System › Power). (The run also keeps Windows awake itself.)
- Close browsers, Discord, Teams, game launchers, OneDrive/Google Drive sync; pause Windows Update.
- Laptop on a hard surface, lid open, not touched during the run.
- Open PowerShell **as Administrator** (right-click › Run as administrator; needed for the CPU energy counter), then:

```powershell
cd <path>\Energy-Efficiency-DL-Model
.\.venv\Scripts\Activate.ps1
Set-ExecutionPolicy -Scope Process Bypass -Force
$T = @{ Tag = "rtx4050"; Label = "RTX 4050 Laptop" }    # RTX 3050 laptop: Tag = "rtx3050"; Label = "RTX 3050 Laptop"
```
Type the `$T` line for **your** laptop.

## 4. The run: one command, leave it

```powershell
.\scripts\review_runs.ps1 -Stage team @T
```

It first checks, in about a minute, everything that would otherwise fail hours later: Administrator window, git name, charger plugged in, CUDA, and your Hugging Face access. If a check fails it says what to fix; fix it and type the same command again.

Then it runs, in order, without you:
1. probe and micro calibration (about 3 min);
2. **decide**: commits the predicted decision to git **before** the sweep (the pre-registration; prints `Decision committed as <hash>`);
3. sweep: 13 configurations × 16 prompts × 3 repeats;
4. freeze: replays every exactness failure with an FP32 copy on the CPU, freezes the fixed baseline;
5. held-out main: 60 prompts × 2 repeats, with DEL and the published controllers; analyses;
6. fair, cap (512-token limit) and base (lean ordinary baseline) checks;
7. reduced draft vocabulary check (about 15 min);
8. headroom: every configuration on 20 held-out prompts (about 1 h); analyses again;
9. packs **`team_results_<tag>.zip`** in the repo folder.

Then it prints **MAINS PART FINISHED** and waits.

**In the morning:** check the window says MAINS PART FINISHED, then **unplug the charger** (battery at least 80 %) and leave the laptop untouched. Two minutes later the battery study starts by itself (about 1 h); then the zip is rewritten and the window prints **ALL DONE**. Plug the charger back in.

If you cannot do the battery part, just close the window: the zip from step 9 is complete for everything else.

**If the window closes, the laptop restarts, or a stage fails:** open the Administrator window again (step 3) and type the **same command**. Finished parts are skipped (`already done … skipped`), so nothing is measured twice. If you already ran part of the old protocol (`-Stage all`), the same command also just continues from where you are.

## 5. Send back

One file from the repo folder: **`team_results_rtx3050.zip`** or **`team_results_rtx4050.zip`**. It contains your results, the decision bundle (proves the decision was committed before the sweep), `nvidia_smi_q.txt`, `git_log.txt` and the run transcript.

## Quick run, about 3-4 h (6 Dec, RTX 3050 starting fresh)

Same as section 4 with `-Quick` added: the prediction test (decide, sweep with 1 repeat, freeze),
the lean held-out check on 30 prompts (`base`) and the reduced draft vocabulary (`dv`); no held-out
main, fair, cap, headroom or battery part. Get the latest code first (`git pull` is fine **before**
the run, when there is no decision commit yet), then:

```powershell
.\scripts\review_runs.ps1 -Stage team @T -Quick
```

When it prints ALL DONE, send `team_results_rtx3050.zip`.

## Shortening a slow run (6 Dec, e.g. the RTX 3050)

The prediction test needs only the sweep and the decision commit; `fair`, `cap` and `headroom` are
optional (already measured on the T4 and the iGPU), and so is the battery part. To drop them **without
stopping the run**, open a second PowerShell window in the repo folder and type:

```powershell
git fetch origin
git checkout origin/review_fixes -- scripts/review_runs.ps1
foreach ($s in 'fair','cap','headroom') { Set-Content "hardware_aware_selective_feedback\results\review\rtx3050\skip_$s.txt" "skipped 6 Dec: run too long on this laptop" }
```

(Use `rtx4050` in the path on the RTX 4050.) A stage that has already started finishes normally; the
others print `skipped` and the run goes on to `base`, `dv` and the zip. The second line also brings
the `dv` path fix (1cb3961). Do **not** `git pull`: it can change the hash of your decision commit.
When the window prints MAINS PART FINISHED, close it and send the zip (no battery part).

## If something goes wrong

| Symptom | What to do |
|---|---|
| `Open PowerShell as Administrator` | Close the window, right-click PowerShell › Run as administrator, step 3, same command |
| `Set a git name first` | Run the `git config` line from step 1, same command |
| `Plug in the charger` | Plug in, same command |
| `CUDA not available` | Update the NVIDIA driver, reboot, rerun the setup script, same command |
| 401 / 403 / "gated repo" | Your Hugging Face access is not approved yet, or you are not logged in: `huggingface-cli login` |
| `CUDA out of memory` | Close every other program, same command |
| `stage … failed` with any other error | Send the last 30 lines of the window and the zip if there is one; do **not** delete the results folder |

**Do not delete or edit anything in `hardware_aware_selective_feedback\results\review\<tag>\`.** If a part must be repeated from scratch, ask first; you will then use a new tag, e.g. `$T.Tag = "rtx4050_retry"`.

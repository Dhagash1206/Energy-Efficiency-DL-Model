# RTX 3050 runbook (teammate): tonight and tomorrow morning

Total: about 6–8 h unattended tonight, then about 1 h on battery tomorrow morning. You only type the commands below. Each stage writes into `hardware_aware_selective_feedback\results\review\final\`.

## 0. Get the code (5 min)

**If you received `teammate.bundle`:**
```powershell
git clone -b review_fixes teammate.bundle Energy-Efficiency-DL-Model
cd Energy-Efficiency-DL-Model
```
**If the branch was pushed instead:**
```powershell
git fetch origin review_fixes
git checkout review_fixes
```
Check that the last commits include "Calibrate-then-decide…" (`git log --oneline -5`).
The run commits its pre-registered decision, so git needs a name once (any name):
```powershell
git config user.name "Your Name"; git config user.email "you@example.com"
```

## 1. Environment (first time only, ~15 min)
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_cuda_3050.ps1
.\.venv\Scripts\Activate.ps1
```
Hugging Face access: your account must have been granted access to `facebook/layerskip-llama3.2-1B`. Log in once with your own token:
```powershell
huggingface-cli login
```

## 2. Before starting (important for clean energy numbers)
- Charger **plugged in**. Windows power mode: **Best performance**.
- Close browsers, Discord, Teams, game launchers, OneDrive/Google Drive sync and Windows Update downloads.
- Laptop on a hard surface, lid open, not touched during the run. Sleep: **Never** while plugged in (Settings › System › Power).
- Open PowerShell **as Administrator** (needed for the CPU energy counter), then `cd` to the repo and activate `.venv`.

## 3. Tonight: one command, in this order (~6–8 h)
```powershell
powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1 -Stage probe
```
Read the output. It must show NVML energy available. "CPU package counter (EMI) available" is desirable; if it says unavailable, check that the shell is Administrator.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1 -Stage all
```
`all` runs: micro calibration (~3 min) → **decide** (commits the predicted decision to git **before** the sweep; this is the pre-registration) → sweep (13 configs × 16 prompts × 3 repeats) → held-out main (60 prompts × 2) → analyses. If it stops with an error, send the last 30 lines of the window; do **not** delete the results folder.

Then, still tonight:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1 -Stage headroom
```

## 4. Tomorrow morning: battery boundary (~1 h)
**Unplug the charger first**, battery ≥ 90 %, same quiet conditions:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1 -Stage boundary
```

## 5. Send back
Zip the folder `hardware_aware_selective_feedback\results\review\final\` and send it, together with the output of:
```powershell
git log --oneline -3
nvidia-smi -q > final_nvidia_smi.txt
```
**Do not rerun a stage that succeeded**: the scripts refuse to overwrite results on purpose. If something must be rerun, use a new tag, e.g. `-Tag final_retry`.

# Review-response experiment runner (Windows, from repo root).
#
#   powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1 -Tag rtx3050 -Label "RTX 3050 Laptop"   # NVIDIA laptop GPU
#   powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1 -Stage main
#   powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1 -Device xpu     # Intel Arc iGPU
#   powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1 -Device cpu     # CPU only
#
# Order (analysis_plan.md section 5): probe -> micro -> decide (prediction committed to git)
# -> sweep -> freeze (FP32 margin replay + Phase 0 under the primary rule) -> main -> analyze.
# The decision is committed BEFORE the sweep runs; main uses the margin-rule freeze.
#
# Before starting: plug in the charger, set Windows power mode to "Best performance",
# close browsers/Discord/OneDrive sync, and leave the laptop untouched on a hard surface.
# Run from an *Administrator* PowerShell if you want the CPU (EMI) counter.

param(
    [ValidateSet("all", "probe", "micro", "decide", "sweep", "freeze", "main", "headroom", "boundary",
                 "dvfs", "quant", "analyze", "fair", "cap", "base", "dv", "team")]
    [string]$Stage = "all",
    # cuda = NVIDIA (NVML energy); xpu = Intel Arc iGPU, cpu = CPU only (EMI package energy).
    [ValidateSet("cuda", "xpu", "cpu")]
    [string]$Device = "cuda",
    # Interpreter, e.g. .venv-xpu\Scripts\python.exe
    [string]$Python = "python",
    [int]$Repeats = 2,
    [int]$Tokens = 256,
    # Every stage of one study must use the same tag so results land in one folder.
    [string]$Tag = "final",
    # Device name used in reports and in the decision commit, e.g. "RTX 4050 Laptop".
    [string]$Label = "",
    # Where the FP32 copy for the exactness replay runs (FP32 1B needs ~5 GB; laptop GPUs use cpu).
    [string]$Fp32Device = "cpu",
    # DVFS study: graphics clocks (MHz) to lock, or power limits (W) if clock locking is refused.
    [int[]]$Clocks = @(1500, 1100, 800),
    [double[]]$PowerLimits = @(60, 45, 30),
    # Short team run (about 3-4 h on a laptop GPU, 6 Dec): sweep with 1 repeat, no held-out main,
    # lean held-out on 30 prompts, no fair/cap/headroom/battery. Keeps the prediction test.
    [switch]$Quick
)
# "all" = probe, micro, decide, sweep, freeze, main, analyze, fair, cap, base, dv (cpu: no main, fair, cap).
# "team" (NVIDIA laptops) = all + headroom + analyze + results zip + battery boundary, resumable.
# headroom, boundary (needs battery), dvfs (needs Administrator) and quant run only when asked
# for by name. fair and cap are exploratory checks (analysis_plan.md section 10, E1 and E2).

$ErrorActionPreference = "Stop"
$out = if ($Device -eq "cuda") { "hardware_aware_selective_feedback\results\review\$Tag" } else { "hardware_aware_selective_feedback\results\review\$Tag`_$Device" }
New-Item -ItemType Directory -Force $out | Out-Null
# Optional stages can be dropped on a slow machine, even while a team run is going: create
# "$out\skip_<stage>.txt" (with the reason) before the stage starts. Allowed: fair, cap, headroom.
if (($Stage -in "fair", "cap", "headroom") -and (Test-Path "$out\skip_$Stage.txt")) {
    Write-Host "== $Stage skipped: $out\skip_$Stage.txt exists" -ForegroundColor Yellow
    exit 0
}

# Per-device protocol (docs/two_day_plan.md section 2).
$Precision = if ($Device -eq "cpu") { "fp32" } else { "fp16" }
$Energy = if ($Device -eq "cuda") { "nvml" } else { "emi" }   # EMI package includes the iGPU
$SweepSplit = "configs\review_heldout.json"                     # 16 development prompts
$MainSplit = "configs\review_heldout.json"                      # 60 held-out prompts
$SweepRepeats = 3
$SweepConfigs = @()                                             # empty = full 13-config grid
$DeviceLabel = "NVIDIA GPU"
if ($Device -eq "xpu") {
    $SweepRepeats = 2; $MainSplit = "configs\review_reduced.json"; $Repeats = 1
    $DeviceLabel = "Intel Arc iGPU"
}
if ($Device -eq "cpu") {
    $SweepRepeats = 1; $SweepSplit = "configs\review_reduced.json"; $Tokens = [Math]::Min($Tokens, 128)
    $SweepConfigs = @("--configs", "d0_k0", "d4_k1", "d4_k2", "d4_k3", "d8_k1", "d8_k2", "d12_k3")
    $DeviceLabel = "Intel Core Ultra CPU"
}
if ($Label) { $DeviceLabel = $Label }
if ($Quick) { $SweepRepeats = 1; $MainSplit = "configs\review_reduced.json" }
if (($Device -ne "cuda") -and ($Stage -in "dvfs", "quant")) { throw "-Stage $Stage needs an NVIDIA GPU" }
$Dev = @("--device", $Device, "--precision", $Precision, "--energy-source", $Energy)

# The Intel XPU torch wheels ship their SYCL/Level Zero runtime in <venv>\Library\bin and
# <venv>\bin. Without these on PATH, Windows resolves umf.dll / ur_loader.dll dependencies
# elsewhere and "import torch" fails with WinError 1920.
$pyExe = Get-Command $Python -ErrorAction SilentlyContinue
if ($pyExe -and $pyExe.Source) {
    $venvRoot = Split-Path (Split-Path $pyExe.Source)
    foreach ($dllDir in "$venvRoot\bin", "$venvRoot\Library\bin") {
        if (Test-Path $dllDir) { $env:PATH = "$dllDir;$env:PATH" }
    }
}

function Invoke-Py {
    param([string[]]$PyArgs)
    Write-Host ">> python $($PyArgs -join ' ')" -ForegroundColor Cyan
    & $Python @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "python exited with $LASTEXITCODE" }
}

# CPU clock log (cpu and xpu): the EMI package energy includes the cores, so log their
# effective clock once a second; the logger stops when this window's process ends.
# hardware_aware_selective_feedback.clock_log joins it with each measurement's timestamps.
if (($Device -ne "cuda") -and ($Stage -ne "analyze")) {
    $clockCsv = Join-Path (Resolve-Path $out) "cpu_clock_$Stage.csv"
    Start-Process powershell -WindowStyle Hidden -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", (Join-Path $PSScriptRoot "cpu_clock_logger.ps1"), "-Out", "`"$clockCsv`"", "-ParentPid", $PID) | Out-Null
    Write-Host "CPU clock log: $clockCsv" -ForegroundColor DarkGray
}

# 0. Teammate single run (docs/teammate_runbook.md): one command collects everything.
#    Pre-flight checks first (minutes, so nothing fails after hours), then every stage in
#    order, each skipped if its output already exists (rerunning the same command resumes),
#    then a results zip. Finally it waits for the charger to be unplugged (the morning) and
#    runs the battery boundary study by itself, then rewrites the zip.
if ($Stage -eq "team") {
    if ($Device -ne "cuda") { throw "-Stage team is for the NVIDIA laptops" }
    Start-Transcript -Append -Path "$out\team_transcript.txt" | Out-Null
    Write-Host "== Pre-flight checks" -ForegroundColor Cyan
    $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)
    if (-not $isAdmin) { throw "Open PowerShell as Administrator (needed for the CPU energy counter), then run again." }
    if (-not ((& git config user.name) -and (& git config user.email))) {
        throw 'Set a git name first: git config user.name "Your Name"; git config user.email "you@example.com"'
    }
    function Get-Mains {   # $true on the charger, $false on battery, $null without a battery
        $bat = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $bat) { return $null }
        $w = Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($w) { return [bool]$w.PowerOnline }
        return ($bat.BatteryStatus -notin 1, 4, 5)   # 1 discharging, 4 low, 5 critical
    }
    function Get-Charge { (Get-CimInstance Win32_Battery | Select-Object -First 1).EstimatedChargeRemaining }
    $bat = Get-Mains
    if (($bat -eq $false) -and -not (Test-Path "$out\headroom_run.json")) {
        throw "Plug in the charger: the main run must be on mains power (the battery part comes at the end)."
    }
    Invoke-Py @("-c", @"
import torch, os
assert torch.cuda.is_available(), 'CUDA not available: update the NVIDIA driver and rerun setup_cuda_3050.ps1'
print('GPU:', torch.cuda.get_device_name(0))
from huggingface_hub import hf_hub_download
from hardware_aware_selective_feedback.run import MODEL, REVISION
hf_hub_download(MODEL, 'config.json', revision=REVISION)
print('Hugging Face access ok:', MODEL)
"@)
    # Keep Windows awake for the whole run (released when this window closes).
    Add-Type -Namespace Team -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
    [void][Team.Power]::SetThreadExecutionState([uint32]"0x80000001")   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

    $self = (Get-Process -Id $PID).Path
    function Invoke-Stage([string]$Name, [string]$Done) {
        if ($Done -and (Test-Path "$out\$Done")) { Write-Host "== $Name already done ($Done), skipped" -ForegroundColor DarkGray; return }
        Write-Host "== [$(Get-Date -Format HH:mm)] stage $Name" -ForegroundColor Cyan
        $a = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $PSCommandPath, "-Stage", $Name, "-Device", $Device,
               "-Python", $Python, "-Repeats", "$Repeats", "-Tokens", "$Tokens", "-Tag", $Tag, "-Fp32Device", $Fp32Device)
        if ($Label) { $a += @("-Label", $Label) }
        if ($Quick) {
            if ($Name -in "main", "fair", "cap", "headroom") { Write-Host "== $Name skipped (-Quick)" -ForegroundColor Yellow; return }
            $a += "-Quick"
        }
        & $self @a
        if ($LASTEXITCODE -ne 0) { throw "stage $Name failed: fix the cause, then run the same command again (finished stages are skipped)" }
    }
    function Save-Package {
        & nvidia-smi -q | Out-File -Encoding utf8 "$out\nvidia_smi_q.txt"
        & git log --oneline -8 | Out-File -Encoding utf8 "$out\git_log.txt"
        $eap = $ErrorActionPreference; $ErrorActionPreference = "Continue"   # git writes progress to stderr
        & git bundle create "$out\decision.bundle" review_fixes --not origin/review_fixes 2>$null
        $ErrorActionPreference = $eap
        $zip = "team_results_$Tag.zip"
        if (Test-Path $zip) { Remove-Item $zip -Force }
        Stop-Transcript | Out-Null   # the transcript file is locked while it is being written
        Compress-Archive -Path $out -DestinationPath $zip
        Start-Transcript -Append -Path "$out\team_transcript.txt" | Out-Null
        Write-Host "Results packed: $((Resolve-Path $zip).Path)  <- send this one file" -ForegroundColor Green
    }
    if ($Quick) { Set-Content -Encoding utf8 "$out\quick_profile.txt" "-Quick team run: sweep 1 repeat, no held-out main, lean held-out on configs\review_reduced.json, no fair/cap/headroom/battery" }
    Invoke-Stage probe ""
    Invoke-Stage micro "micro_raw.json"
    Invoke-Stage decide "decision_commit.txt"
    Invoke-Stage sweep "p4_sweep.json"
    Invoke-Stage freeze "phase0.json"
    Invoke-Stage main "p5_live.json"
    Invoke-Stage analyze ""
    Invoke-Stage fair "review_stats_fair.json"
    Invoke-Stage cap "cap512_analysis.json"
    Invoke-Stage base "heldout_lean_analysis.json"
    Invoke-Stage dv "diag_dv.json"
    Invoke-Stage headroom "headroom_run.json"
    Invoke-Stage analyze ""
    Save-Package
    if ((-not $Quick) -and ($null -ne $bat) -and -not (Test-Path "$out\boundary.json")) {
        Write-Host ""
        Write-Host "MAINS PART FINISHED. In the morning: unplug the charger (battery 80 % or more), leave the" -ForegroundColor Yellow
        Write-Host "laptop untouched; the battery study (about 1 h) starts by itself 2 minutes after unplugging." -ForegroundColor Yellow
        Write-Host "If you cannot do the battery part, close this window and send $((Resolve-Path "team_results_$Tag.zip").Path)." -ForegroundColor Yellow
        $deadline = (Get-Date).AddHours(16)
        while ((Get-Date) -lt $deadline) {
            if (((Get-Mains) -eq $false) -and ((Get-Charge) -ge 80)) { break }
            Start-Sleep -Seconds 60
        }
        if (((Get-Mains) -eq $false) -and ((Get-Charge) -ge 80)) {
            Write-Host "On battery ($(Get-Charge) %): starting in 2 minutes." -ForegroundColor Cyan
            Start-Sleep -Seconds 120
            Invoke-Stage boundary "boundary.json"
            Save-Package
        } else {
            Write-Host "Battery part not run (charger never unplugged at 80 % or more). Send the zip as it is." -ForegroundColor Yellow
        }
    }
    Write-Host "ALL DONE. Send team_results_$Tag.zip (one file)." -ForegroundColor Green
    Stop-Transcript | Out-Null
    exit 0
}

# 1. Which counters work? GPU (NVML) is required; CPU package (EMI) is optional.
#    Also make sure the pinned GSM8K/HumanEval files are in the local cache
#    (the split loader only reads the cache; run.source_file downloads them).
$cpuFlag = @()
if ($Stage -in "all", "probe") {
    Invoke-Py @("-c", "from hardware_aware_selective_feedback.run import source_file; source_file('gsm8k','train'); source_file('gsm8k','test'); source_file('humaneval'); print('datasets cached')")
}
if (($Device -ne "cuda") -and ($Stage -in "all", "probe", "micro", "sweep", "main", "fair", "cap", "base", "dv")) {
    # On the iGPU and CPU, package energy (EMI) is the primary meter: it must work.
    & $Python -m hardware_aware_selective_feedback.measurement --device cpu --energy-source emi | Tee-Object "$out\cpu_probe.json"
    if (-not ((Get-Content "$out\cpu_probe.json" -Raw) -match '"energy_available": true')) {
        throw "EMI package energy unavailable: run from an Administrator PowerShell."
    }
}
if (($Device -eq "cuda") -and ($Stage -in "all", "probe", "main", "headroom", "micro", "boundary", "dvfs", "quant", "fair", "cap", "base", "dv")) {
    Invoke-Py @("-m", "hardware_aware_selective_feedback.measurement", "--device", "cuda", "--energy-source", "nvml")
    & $Python -m hardware_aware_selective_feedback.measurement --device cpu --energy-source emi | Tee-Object "$out\cpu_probe.json"
    if ((Get-Content "$out\cpu_probe.json" -Raw) -match '"energy_available": true') {
        $cpuFlag = @("--cpu-energy-source", "emi")
        Write-Host "CPU package counter (EMI) available: CPU energy will be recorded." -ForegroundColor Green
    } else {
        Write-Host "CPU counter unavailable (try an Administrator shell). Continuing GPU-only; host-power sensitivity covers this." -ForegroundColor Yellow
    }
}

# 2. Calibrate-then-decide (analysis_plan.md section 5): 6 design configs x 6 prompts.
if ($Stage -in "all", "micro") {
    Invoke-Py (@(
        "-m", "hardware_aware_selective_feedback.micro_calibrate",
        "--split-config", $SweepSplit, "--prompts", "6", "--tokens", "$Tokens",
        "--task-stops", "--min-measure-seconds", "1.0",
        "--output", "$out\micro.json"
    ) + $Dev + $cpuFlag)
}

# 2a. Commit the decision BEFORE the sweep, so the sweep is a confirmatory test.
if ($Stage -in "all", "decide") {
    Invoke-Py @("-m", "hardware_aware_selective_feedback.decide",
        "--micro", "$out\micro_raw.json", "--device-label", $DeviceLabel,
        "--output", "$out\decision.json")
    & git add -f "$out\decision.json" "$out\micro.json" "$out\micro_raw.json"
    & git commit -m "Pre-registered decision for $DeviceLabel ($Tag)" -- "$out\decision.json" "$out\micro.json" "$out\micro_raw.json"
    if ($LASTEXITCODE -ne 0) { throw "git commit of the decision failed; do not run the sweep before it is committed" }
    $hash = (& git rev-parse HEAD).Trim()
    Set-Content -Encoding utf8 "$out\decision_commit.txt" $hash
    Write-Host "Decision committed as $hash" -ForegroundColor Green
}

# 3. Development sweep with repeats and randomised order (review point 6).
if ($Stage -in "all", "sweep") {
    if (($Stage -eq "all") -and -not (Test-Path "$out\decision_commit.txt")) { throw "No committed decision" }
    Invoke-Py (@(
        "-m", "hardware_aware_selective_feedback.baseline_selection",
        "--split-config", $SweepSplit,
        "--tokens", "$Tokens", "--repeats", "$SweepRepeats",
        "--task-stops", "--min-measure-seconds", "1.0",
        "--output-frozen", "$out\frozen_fixed_baseline.json",
        "--output-report", "$out\p4_sweep.json"
    ) + $Dev + $SweepConfigs + $cpuFlag)
}

# 3a. Freeze the fixed baseline under the primary admission rule (analysis_plan.md
#     sections 3-4): replay every exactness failure with an FP32 copy, then Phase 0.
if ($Stage -in "all", "freeze") {
    if (-not (Test-Path "$out\p4_sweep.json")) { throw "Run -Stage sweep first (no $out\p4_sweep.json)" }
    Invoke-Py @("-m", "hardware_aware_selective_feedback.exactness_margins",
        "--sweep", "$out\p4_sweep.json", "--device", $Device, "--fp32-device", $Fp32Device,
        "--output", "$out\margins.json")
    $p0 = @("-m", "hardware_aware_selective_feedback.phase0", "--sweep", "$out\p4_sweep.json",
            "--margins", "$out\margins.json", "--rule", "margin",
            "--write-frozen", "$out\frozen_primary.json",
            "--title", "Phase 0: $DeviceLabel sweep", "--output", "$out\phase0.json")
    if (Test-Path "$out\micro_raw.json") { $p0 += @("--micro", "$out\micro_raw.json") }
    Invoke-Py $p0
}

# 4. Held-out benchmark: 30 GSM8K (5-shot) + 30 HumanEval (iGPU: 15 + 15), task stop
#    strings, token cap, repeated measurement windows, idle calibration,
#    temperature logging and cooldown (review points 1, 2, 5, 6). Not run on the CPU.
if (($Stage -in "all", "main") -and ($Device -ne "cpu")) {
    $frozen = if (Test-Path "$out\frozen_primary.json") { "$out\frozen_primary.json" } else { "$out\frozen_fixed_baseline.json" }
    if (-not (Test-Path $frozen)) { throw "Run -Stage sweep first (no $frozen)" }
    Invoke-Py (@(
        "-m", "hardware_aware_selective_feedback.run",
        "--split-config", $MainSplit,
        "--tokens", "$Tokens", "--repeats", "$Repeats",
        "--task-stops", "--task-quality",
        "--min-measure-seconds", "1.0",
        "--idle-seconds", "2", "--idle-samples", "5",
        "--cooldown-seconds", "5",
        "--observer-pairs", "8",
        "--include-del", "--controller-study", "--published-baselines",
        "--frozen-baseline", $frozen,
        "--output", "$out\p5_live.json"
    ) + $Dev + $cpuFlag)
}

# 3c. Measurement-boundary study (A3): UNPLUG THE CHARGER FIRST. ~45-60 min.
#     Same 12 held-out prompts per policy; GPU, CPU-package and battery energy.
if ($Stage -eq "boundary") {
    Invoke-Py @(
        "-m", "hardware_aware_selective_feedback.boundary_study",
        "--split-config", "configs\review_heldout.json", "--block-prompts", "12",
        "--rounds", "2", "--device", $Device, "--precision", $Precision, "--tokens", "$Tokens",
        "--cpu-energy-source", $(if ($cpuFlag) { "emi" } else { "none" }),
        "--output", "$out\boundary.json"
    )
}

# 3d. DVFS x speculation (B1): reduced sweep at several GPU clocks (Administrator
#     shell). Falls back to power limits when the driver refuses clock locking.
if ($Stage -eq "dvfs") {
    $reduced = @("d0_k0", "d4_k1", "d4_k2", "d4_k3", "d8_k1", "d8_k2", "d12_k3")
    $useClocks = $true
    foreach ($mhz in $Clocks) {
        try {
            Invoke-Py (@("-m", "hardware_aware_selective_feedback.baseline_selection",
                "--split-config", "configs\review_heldout.json", "--device", "cuda", "--precision", "fp16",
                "--tokens", "$Tokens", "--repeats", "2", "--task-stops", "--min-measure-seconds", "1.0",
                "--configs") + $reduced + @("--gpu-clock-mhz", "$mhz",
                "--output-frozen", "$out\dvfs_clock$mhz`_frozen.json", "--output-report", "$out\dvfs_clock$mhz.json"))
        } catch {
            Write-Host "Clock locking refused ($_). Switching to power limits." -ForegroundColor Yellow
            $useClocks = $false
            break
        }
    }
    if (-not $useClocks) {
        foreach ($watts in $PowerLimits) {
            try {
                Invoke-Py (@("-m", "hardware_aware_selective_feedback.baseline_selection",
                    "--split-config", "configs\review_heldout.json", "--device", "cuda", "--precision", "fp16",
                    "--tokens", "$Tokens", "--repeats", "2", "--task-stops", "--min-measure-seconds", "1.0",
                    "--configs") + $reduced + @("--gpu-power-limit-w", "$watts",
                    "--output-frozen", "$out\dvfs_power$watts`_frozen.json", "--output-report", "$out\dvfs_power$watts.json"))
            } catch {
                Write-Host "Power limits refused too. Fallback: for each Windows power mode" -ForegroundColor Yellow
                Write-Host "  (Settings > System > Power > Power mode), run -Stage sweep -Tag mode_<name>;"
                Write-Host "  actual GPU clocks are logged per request (gpu_clock_mhz)."
                break
            }
        }
    }
}

# 3e. Speculation on top of quantisation (B2). Needs bitsandbytes with CUDA.
if ($Stage -eq "quant") {
    $reduced = @("d0_k0", "d4_k1", "d4_k2", "d4_k3", "d8_k1", "d8_k2", "d12_k3")
    foreach ($q in @("int8", "int4")) {
        Invoke-Py (@("-m", "hardware_aware_selective_feedback.baseline_selection",
            "--split-config", "configs\review_heldout.json", "--device", "cuda", "--precision", "fp16",
            "--tokens", "$Tokens", "--repeats", "2", "--task-stops", "--min-measure-seconds", "1.0",
            "--quantize", $q, "--configs") + $reduced + @(
            "--output-frozen", "$out\quant_$q`_frozen.json", "--output-report", "$out\quant_$q.json"))
    }
}

# 3b. OPTIONAL held-out oracle: every fixed arm on 20 held-out prompts (about 1 h).
#     The sweep already gives the development-set oracle at no extra GPU cost.
if ($Stage -eq "headroom") {
    Invoke-Py (@(
        "-m", "hardware_aware_selective_feedback.run",
        "--split-config", "configs\review_headroom.json",
        "--tokens", "$Tokens", "--repeats", "2",
        "--task-stops", "--task-quality", "--min-measure-seconds", "1.0",
        "--headroom-arms", "--frozen-baseline", $(if (Test-Path "$out\frozen_primary.json") { "$out\frozen_primary.json" } else { "$out\frozen_fixed_baseline.json" }),
        "--output", "$out\headroom_run.json"
    ) + $Dev + $cpuFlag)
}

# 4. Statistics for the response (CPU-only, can run on any machine).
if ($Stage -in "all", "analyze") {
  if (Test-Path "$out\p4_sweep.json") {
    $p0 = @("-m", "hardware_aware_selective_feedback.phase0", "--sweep", "$out\p4_sweep.json",
            "--title", "Phase 0: $DeviceLabel sweep", "--output", "$out\phase0.json")
    if (Test-Path "$out\micro_raw.json") { $p0 += @("--micro", "$out\micro_raw.json") }
    if (Test-Path "$out\margins.json") { $p0 += @("--margins", "$out\margins.json") }
    Invoke-Py $p0
  }
  if (Test-Path "$out\p5_live.json") {
    Invoke-Py @("-m", "hardware_aware_selective_feedback.controller_study",
        "--experiment-file", "$out\p5_live.json", "--output", "$out\p6_controller.json")
    Invoke-Py @("-m", "hardware_aware_selective_feedback.paired_analysis",
        "--report", "$out\p5_live.json", "--output", "$out\p7_paired.json")
    Invoke-Py @("-m", "hardware_aware_selective_feedback.review_analysis",
        "$out\p5_live.json", "--output", "$out\review_stats.json")
  }
    if ((Test-Path "$out\p4_sweep.json") -and (Test-Path "$out\p5_live.json")) {
        Invoke-Py @("-m", "hardware_aware_selective_feedback.headroom",
            "$out\p4_sweep.json", "--output", "$out\headroom_dev.json")
        Invoke-Py @("-m", "hardware_aware_selective_feedback.energy_model",
            "$out\p4_sweep.json", "--eval-report", "$out\p5_live.json",
            "--output", "$out\energy_model.json")
    }
    if (Test-Path "$out\headroom_run.json") {
        Invoke-Py @("-m", "hardware_aware_selective_feedback.headroom",
            "$out\headroom_run.json", "--output", "$out\headroom_heldout.json")
    }
    if (Test-Path "$out\p4_sweep.json") {
        # The CPU has no held-out main run, so neither measured headroom file exists there.
        $ht = @("-m", "hardware_aware_selective_feedback.headroom_theory", "$out\p4_sweep.json",
                "--output", "$out\headroom_theory.json")
        foreach ($m in "$out\headroom_heldout.json", "$out\headroom_dev.json") {
            if (Test-Path $m) { $ht += @("--measured", $m); break }
        }
        Invoke-Py $ht
    }
    if ((Test-Path "$out\micro_raw.json") -and (Test-Path "$out\p4_sweep.json")) {
        Invoke-Py @("-m", "hardware_aware_selective_feedback.micro_calibrate",
            "--score", "$out\micro_raw.json", "--against", "$out\p4_sweep.json",
            "--output", "$out\micro_vs_sweep.json")
    }
    foreach ($extra in (Get-ChildItem "$out" -Filter "dvfs_*.json" -ErrorAction SilentlyContinue) +
                       (Get-ChildItem "$out" -Filter "quant_int*.json" -ErrorAction SilentlyContinue)) {
        if ($extra.Name -like "*_frozen.json" -or $extra.Name -like "*_model.json") { continue }
        Invoke-Py @("-m", "hardware_aware_selective_feedback.energy_model", $extra.FullName,
            "--output", ($extra.FullName -replace "\.json$", "_model.json"))
    }
    Invoke-Py @("-m", "hardware_aware_selective_feedback.journal_figures", "$out")
    Write-Host "Done. Read the .md files in $out" -ForegroundColor Green
}

# 5. Exploratory E1 (analysis_plan.md section 10): the held-out run again, with the
#    controllers admitted under the same margin rule as the frozen baseline, so a
#    near-tie mismatch no longer removes a configuration from them (review point 2).
if (($Stage -in "all", "fair") -and ($Device -ne "cpu")) {
    if (-not (Test-Path "$out\phase0.json")) { throw "Run -Stage freeze first (no $out\phase0.json)" }
    $frozen = if (Test-Path "$out\frozen_primary.json") { "$out\frozen_primary.json" } else { "$out\frozen_fixed_baseline.json" }
    $admitted = (& $Python -m hardware_aware_selective_feedback.admitted admitted "$out\phase0.json").Trim()
    if ($LASTEXITCODE -ne 0) { throw "could not read the admitted configurations" }
    Write-Host "Margin-admitted configurations: $admitted" -ForegroundColor Green
    if (-not (Test-Path "$out\p5_fair.json")) {
        Invoke-Py (@(
            "-m", "hardware_aware_selective_feedback.run",
            "--split-config", $MainSplit,
            "--tokens", "$Tokens", "--repeats", "$Repeats",
            "--task-stops", "--task-quality",
            "--min-measure-seconds", "1.0",
            "--idle-seconds", "2", "--idle-samples", "5",
            "--cooldown-seconds", "5",
            "--observer-pairs", "8",
            "--include-del", "--controller-study", "--published-baselines",
            "--frozen-baseline", $frozen, "--admitted-configs", $admitted,
            "--output", "$out\p5_fair.json"
        ) + $Dev + $cpuFlag)
    }
    Invoke-Py @("-m", "hardware_aware_selective_feedback.review_analysis",
        "$out\p5_fair.json", "--output", "$out\review_stats_fair.json")
    Invoke-Py @("-m", "hardware_aware_selective_feedback.controller_study",
        "--experiment-file", "$out\p5_fair.json", "--output", "$out\p6_fair.json")
}

# 6. Exploratory E2: ordinary vs the frozen and the decided configuration on the
#    held-out prompts with a 512-token cap, so few runs hit the cap (review point 5).
if (($Stage -in "all", "cap") -and ($Device -ne "cpu")) {
    $frozen = if (Test-Path "$out\frozen_primary.json") { "$out\frozen_primary.json" } else { "$out\frozen_fixed_baseline.json" }
    if (-not (Test-Path $frozen)) { throw "Run -Stage freeze first (no $frozen)" }
    $capConfigs = @("d0_k0", (& $Python -m hardware_aware_selective_feedback.admitted frozen $frozen).Trim())
    if (Test-Path "$out\decision.json") {
        $decided = (& $Python -m hardware_aware_selective_feedback.admitted decision "$out\decision.json").Trim()
        if ($capConfigs -notcontains $decided) { $capConfigs += $decided }
    }
    $capConfigs = @($capConfigs | Select-Object -Unique)
    Write-Host "512-token cap configurations: $($capConfigs -join ' ')" -ForegroundColor Green
    if (-not (Test-Path "$out\cap512_heldout.json")) {
        Invoke-Py (@(
            "-m", "hardware_aware_selective_feedback.baseline_selection",
            "--split-config", $MainSplit, "--split", "test", "--max-prompt-tokens", "2048",
            "--tokens", "512", "--repeats", "1", "--task-stops", "--min-measure-seconds", "1.0",
            "--idle-seconds", "2", "--idle-samples", "5",
            "--output-frozen", "$out\cap512_unused_frozen.json", "--output-report", "$out\cap512_heldout.json",
            "--configs") + $capConfigs + $Dev + $cpuFlag)
    }
    Invoke-Py @("-m", "hardware_aware_selective_feedback.explore_analysis",
        "$out\cap512_heldout.json", "--output", "$out\cap512_analysis.json",
        "--title", "$DeviceLabel held-out, 512-token cap (exploratory)")
}

# 7. Lean ordinary baseline (exploratory, analysis_plan.md section 10, E4). engine.generate
#    pays per-cycle bookkeeping on every ordinary token; on the T4 1B the model's own
#    forward/cache loop (native_greedy) is ~12 % faster. (a) diag_ordinary times ordinary
#    decoding three ways next to the chosen configs; (b) the held-out prompts again with
#    ordinary decoding through that lean loop, against the frozen and the decided configs.
if ($Stage -in "all", "base") {
    $frozen = if (Test-Path "$out\frozen_primary.json") { "$out\frozen_primary.json" } else { "$out\frozen_fixed_baseline.json" }
    if (-not (Test-Path $frozen)) { throw "Run -Stage freeze first (no $frozen)" }
    $baseConfigs = @("d0_k0", (& $Python -m hardware_aware_selective_feedback.admitted frozen $frozen).Trim())
    if (Test-Path "$out\decision.json") {
        $decided = (& $Python -m hardware_aware_selective_feedback.admitted decision "$out\decision.json").Trim()
        if ($baseConfigs -notcontains $decided) { $baseConfigs += $decided }
    }
    $baseConfigs = @($baseConfigs | Select-Object -Unique)
    $specConfigs = @($baseConfigs | Where-Object { $_ -ne "d0_k0" })
    $baseSplit = if ($Device -eq "cpu") { "configs\review_reduced.json" } else { $MainSplit }
    Write-Host "Lean-baseline configurations: $($baseConfigs -join ' ')" -ForegroundColor Green
    if (-not (Test-Path "$out\diag_ordinary.json")) {
        Invoke-Py (@("-m", "hardware_aware_selective_feedback.diag_ordinary",
            "--split-config", $SweepSplit, "--prompts", "6", "--tokens", "$([Math]::Min($Tokens, 128))",
            "--device", $Device, "--precision", $Precision, "--energy-source", $Energy,
            "--output", "$out\diag_ordinary.json", "--configs") + $specConfigs)
    }
    if (-not (Test-Path "$out\heldout_lean.json")) {
        Invoke-Py (@(
            "-m", "hardware_aware_selective_feedback.baseline_selection",
            "--split-config", $baseSplit, "--split", "test", "--max-prompt-tokens", "2048",
            "--tokens", "$Tokens", "--repeats", "1", "--task-stops", "--min-measure-seconds", "1.0",
            "--idle-seconds", "2", "--idle-samples", "5", "--ordinary-impl", "hf",
            "--output-frozen", "$out\heldout_lean_unused_frozen.json", "--output-report", "$out\heldout_lean.json",
            "--configs") + $baseConfigs + $Dev + $cpuFlag)
    }
    if (-not (Test-Path "$out\heldout_lean_analysis.json")) {
        Invoke-Py @("-m", "hardware_aware_selective_feedback.explore_analysis",
            "$out\heldout_lean.json", "--output", "$out\heldout_lean_analysis.json",
            "--title", "$DeviceLabel held-out, lean ordinary baseline (exploratory)")
    }
}

# 8. Reduced-vocabulary draft head (research_plan.md H2; exploratory). The 1B LM head
#    (128k ids) is ~21 % of a full pass and every draft step pays it. diag_ordinary times
#    the frozen and decided configurations with the full head and with draft heads of
#    8k/16k/32k ids (chosen from calibration-prompt tokens only; outputs stay exact because
#    the full model verifies every token) next to ordinary decoding. About 15 min on a GPU.
if ($Stage -in "all", "dv") {
    $frozen = if (Test-Path "$out\frozen_primary.json") { "$out\frozen_primary.json" } else { "$out\frozen_fixed_baseline.json" }
    if (-not (Test-Path $frozen)) { throw "Run -Stage freeze first (no $frozen)" }
    $dvConfigs = @((& $Python -m hardware_aware_selective_feedback.admitted frozen $frozen).Trim())
    if (Test-Path "$out\decision.json") {
        $dvConfigs += (& $Python -m hardware_aware_selective_feedback.admitted decision "$out\decision.json").Trim()
    }
    $dvConfigs = @($dvConfigs | Where-Object { $_ -and ($_ -ne "d0_k0") } | Select-Object -Unique)
    if (-not $dvConfigs) { $dvConfigs = @("d4_k2", "d4_k3") }   # frozen = ordinary: time the usual candidates
    Write-Host "Draft-vocabulary configurations: $($dvConfigs -join ' ')" -ForegroundColor Green
    $dvPrompts = if ($Device -eq "cpu") { "6" } else { "12" }
    $dvTokens = if ($Device -eq "cpu") { "64" } else { "128" }
    if (-not (Test-Path "$out\diag_dv.json")) {
        Invoke-Py (@("-m", "hardware_aware_selective_feedback.diag_ordinary",
            "--split-config", $SweepSplit, "--prompts", $dvPrompts, "--tokens", $dvTokens,
            "--device", $Device, "--precision", $Precision, "--energy-source", $Energy,
            "--draft-vocab", "8192", "16384", "32768",
            "--output", "$out\diag_dv.json", "--configs") + $dvConfigs)
    }
}

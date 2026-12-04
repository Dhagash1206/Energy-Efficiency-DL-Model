# Review-response experiment runner (RTX 3050 laptop, Windows, from repo root).
#
#   powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1            # everything
#   powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1 -Stage main
#
# Before starting: plug in the charger, set Windows power mode to "Best performance",
# close browsers/Discord/OneDrive sync, and leave the laptop untouched on a hard surface.
# Run from an *Administrator* PowerShell if you want the CPU (EMI) counter.

param(
    [ValidateSet("all", "probe", "sweep", "main", "analyze")]
    [string]$Stage = "all",
    [int]$Repeats = 2,
    [int]$Tokens = 256,
    [string]$Tag = (Get-Date -Format "yyyyMMdd-HHmm")
)

$ErrorActionPreference = "Stop"
$out = "hardware_aware_selective_feedback\results\review\$Tag"
New-Item -ItemType Directory -Force $out | Out-Null

function Invoke-Py {
    param([string[]]$PyArgs)
    Write-Host ">> python $($PyArgs -join ' ')" -ForegroundColor Cyan
    & python @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "python exited with $LASTEXITCODE" }
}

# 1. Which counters work? GPU (NVML) is required; CPU package (EMI) is optional.
$cpuFlag = @()
if ($Stage -in "all", "probe", "main") {
    Invoke-Py @("-m", "hardware_aware_selective_feedback.measurement", "--device", "cuda", "--energy-source", "nvml")
    & python -m hardware_aware_selective_feedback.measurement --device cpu --energy-source emi | Tee-Object "$out\cpu_probe.json"
    if ((Get-Content "$out\cpu_probe.json" -Raw) -match '"energy_available": true') {
        $cpuFlag = @("--cpu-energy-source", "emi")
        Write-Host "CPU package counter (EMI) available: CPU energy will be recorded." -ForegroundColor Green
    } else {
        Write-Host "CPU counter unavailable (try an Administrator shell). Continuing GPU-only; host-power sensitivity covers this." -ForegroundColor Yellow
    }
}

# 2. Development sweep with repeats and randomised order (review point 6).
if ($Stage -in "all", "sweep") {
    Invoke-Py @(
        "-m", "hardware_aware_selective_feedback.baseline_selection",
        "--split-config", "configs\review_heldout.json",
        "--device", "cuda", "--precision", "fp16",
        "--tokens", "$Tokens", "--repeats", "3",
        "--task-stops", "--min-measure-seconds", "1.0",
        "--output-frozen", "$out\frozen_fixed_baseline.json",
        "--output-report", "$out\p4_sweep.json"
    )
}

# 3. Held-out 60-prompt benchmark: 30 GSM8K (5-shot) + 30 HumanEval, task stop
#    strings, 256-token cap, repeated measurement windows, idle calibration,
#    GPU temperature logging and cooldown (review points 1, 2, 5, 6).
if ($Stage -in "all", "main") {
    $frozen = "$out\frozen_fixed_baseline.json"
    if (-not (Test-Path $frozen)) { $frozen = "data_splits\frozen_fixed_baseline.json" }
    Invoke-Py (@(
        "-m", "hardware_aware_selective_feedback.run",
        "--split-config", "configs\review_heldout.json",
        "--device", "cuda", "--precision", "fp16",
        "--tokens", "$Tokens", "--repeats", "$Repeats",
        "--task-stops", "--task-quality",
        "--min-measure-seconds", "1.0",
        "--idle-seconds", "2", "--idle-samples", "5",
        "--cooldown-seconds", "5",
        "--observer-pairs", "8",
        "--include-del", "--controller-study",
        "--frozen-baseline", $frozen,
        "--output", "$out\p5_live.json"
    ) + $cpuFlag)
}

# 4. Statistics for the response (CPU-only, can run on any machine).
if ($Stage -in "all", "analyze") {
    Invoke-Py @("-m", "hardware_aware_selective_feedback.controller_study",
        "--experiment-file", "$out\p5_live.json", "--output", "$out\p6_controller.json")
    Invoke-Py @("-m", "hardware_aware_selective_feedback.paired_analysis",
        "--report", "$out\p5_live.json", "--output", "$out\p7_paired.json")
    Invoke-Py @("-m", "hardware_aware_selective_feedback.review_analysis",
        "$out\p5_live.json", "--output", "$out\review_stats.json")
    Write-Host "Done. Read $out\review_stats.md and $out\p6_controller.md" -ForegroundColor Green
}

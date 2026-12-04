# Review-response experiment runner (RTX 3050 laptop, Windows, from repo root).
#
#   powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1            # everything
#   powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1 -Stage main
#
# Before starting: plug in the charger, set Windows power mode to "Best performance",
# close browsers/Discord/OneDrive sync, and leave the laptop untouched on a hard surface.
# Run from an *Administrator* PowerShell if you want the CPU (EMI) counter.

param(
    [ValidateSet("all", "probe", "sweep", "micro", "main", "headroom", "boundary", "dvfs", "quant",
                 "analyze")]
    [string]$Stage = "all",
    [int]$Repeats = 2,
    [int]$Tokens = 256,
    # Every stage of one study must use the same tag so results land in one folder.
    [string]$Tag = "final",
    # DVFS study: graphics clocks (MHz) to lock, or power limits (W) if clock locking is refused.
    [int[]]$Clocks = @(1500, 1100, 800),
    [double[]]$PowerLimits = @(60, 45, 30)
)
# "all" = probe, sweep, micro, main, analyze. headroom, boundary (needs battery),
# dvfs (needs Administrator) and quant run only when asked for by name.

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
#    Also make sure the pinned GSM8K/HumanEval files are in the local cache
#    (the split loader only reads the cache; run.source_file downloads them).
$cpuFlag = @()
if ($Stage -in "all", "probe") {
    Invoke-Py @("-c", "from hardware_aware_selective_feedback.run import source_file; source_file('gsm8k','train'); source_file('gsm8k','test'); source_file('humaneval'); print('datasets cached')")
}
if ($Stage -in "all", "probe", "main", "headroom", "micro", "boundary", "dvfs", "quant") {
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
        "--include-del", "--controller-study", "--published-baselines",
        "--frozen-baseline", $frozen,
        "--output", "$out\p5_live.json"
    ) + $cpuFlag)
}

# 2b. Zero-sweep micro-calibration (A2): 6 design configs x 6 prompts, ~2-3 min.
if ($Stage -in "all", "micro") {
    Invoke-Py (@(
        "-m", "hardware_aware_selective_feedback.micro_calibrate",
        "--split-config", "configs\review_heldout.json", "--prompts", "6",
        "--device", "cuda", "--precision", "fp16", "--tokens", "$Tokens",
        "--task-stops", "--min-measure-seconds", "1.0",
        "--output", "$out\micro.json"
    ) + $cpuFlag)
}

# 3c. Measurement-boundary study (A3): UNPLUG THE CHARGER FIRST. ~45-60 min.
#     Same 12 held-out prompts per policy; GPU, CPU-package and battery energy.
if ($Stage -eq "boundary") {
    Invoke-Py @(
        "-m", "hardware_aware_selective_feedback.boundary_study",
        "--split-config", "configs\review_heldout.json", "--block-prompts", "12",
        "--rounds", "2", "--device", "cuda", "--precision", "fp16", "--tokens", "$Tokens",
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
        "--device", "cuda", "--precision", "fp16",
        "--tokens", "$Tokens", "--repeats", "2",
        "--task-stops", "--task-quality", "--min-measure-seconds", "1.0",
        "--headroom-arms", "--frozen-baseline", "$out\frozen_fixed_baseline.json",
        "--output", "$out\headroom_run.json"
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
    if (Test-Path "$out\p4_sweep.json") {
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
        $measured = if (Test-Path "$out\headroom_heldout.json") { "$out\headroom_heldout.json" } else { "$out\headroom_dev.json" }
        Invoke-Py @("-m", "hardware_aware_selective_feedback.headroom_theory",
            "$out\p4_sweep.json", "--measured", $measured, "--output", "$out\headroom_theory.json")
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

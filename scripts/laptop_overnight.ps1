# Overnight chain on the Intel Core Ultra laptop (CPU; Arc iGPU if its environment works).
# Each device: probe -> micro -> decide (committed to git) -> sweep -> freeze -> analyze.
# The iGPU held-out main (30 prompts) runs tomorrow morning: -Device xpu -Stage main.
#
# Run from an Administrator PowerShell in the repo root, charger plugged in,
# power mode "Best performance", everything else closed:
#   powershell -ExecutionPolicy Bypass -File scripts\laptop_overnight.ps1

param(
    [string]$Python = ".venv-cpu\Scripts\python.exe",
    [string]$Tag = "final",
    # The XPU torch build fails to load on this laptop (WinError 1920), so the default is CPU only.
    # With a working XPU environment: -Devices xpu,cpu -Python .venv-xpu\Scripts\python.exe
    [string[]]$Devices = @("cpu")
)
$ErrorActionPreference = "Continue"
$log = "hardware_aware_selective_feedback\results\review\laptop_overnight_$(Get-Date -Format yyyyMMdd_HHmm).log"
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null

function Invoke-Device([string]$Device, [string[]]$Stages) {
    foreach ($stage in $Stages) {
        $start = Get-Date
        "[$($start.ToString('HH:mm:ss'))] $Device $stage" | Tee-Object -Append $log
        & powershell -ExecutionPolicy Bypass -File scripts\review_runs.ps1 -Device $Device -Stage $stage -Tag $Tag -Python $Python *>> $log
        $ok = $LASTEXITCODE -eq 0
        "[$((Get-Date).ToString('HH:mm:ss'))] $Device $stage $(if ($ok) {'OK'} else {'FAILED'}) $([int]((Get-Date) - $start).TotalSeconds)s" | Tee-Object -Append $log
        if (-not $ok -and $stage -in "probe", "micro", "decide") { return }   # never sweep without a committed decision
    }
}

foreach ($d in $Devices) { Invoke-Device $d @("probe", "micro", "decide", "sweep", "freeze", "analyze") }
"done" | Tee-Object -Append $log

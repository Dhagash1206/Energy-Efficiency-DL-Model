# Logs the CPU's effective clock once a second to a CSV until the parent process exits.
# Started by review_runs.ps1 for -Device cpu and xpu (the EMI package energy includes the
# cores, so a change in clock is a change in energy per token that is not the decoder's).
#
#   effective MHz = Processor Frequency (nominal) x % Processor Performance / 100
#
# Each row has a Unix timestamp; measurement records carry t_start_unix / t_end_unix, and
# clock_log.py joins the two. Cost: one Get-Counter sample a second (well under 1 % of a core).
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [int]$ParentPid = 0,
    [int]$IntervalSeconds = 1
)
$ErrorActionPreference = "Stop"
$counters = @(
    '\Processor Information(_Total)\% Processor Performance',
    '\Processor Information(_Total)\Processor Frequency',
    '\Processor Information(_Total)\% Processor Utility'
)
$new = -not (Test-Path $Out)
$w = New-Object System.IO.StreamWriter($Out, $true)
$w.AutoFlush = $true
if ($new) { $w.WriteLine("t_unix,iso,perf_pct,nominal_mhz,effective_mhz,utility_pct") }
$inv = [System.Globalization.CultureInfo]::InvariantCulture
try {
    while ($true) {
        if ($ParentPid -and -not (Get-Process -Id $ParentPid -ErrorAction SilentlyContinue)) { break }
        try {
            $s = (Get-Counter -Counter $counters -SampleInterval $IntervalSeconds -MaxSamples 1).CounterSamples
        } catch { Start-Sleep -Seconds $IntervalSeconds; continue }
        $v = @{}
        foreach ($c in $s) { $v[$c.Path.Split('\')[-1]] = $c.CookedValue }
        $perf = $v['% processor performance']; $nom = $v['processor frequency']; $util = $v['% processor utility']
        $now = [DateTimeOffset]::Now
        $t = $now.ToUnixTimeMilliseconds() / 1000.0
        $w.WriteLine([string]::Format($inv, "{0:F3},{1},{2:F2},{3:F0},{4:F1},{5:F2}",
            $t, $now.ToString("o"), $perf, $nom, $nom * $perf / 100.0, $util))
    }
} finally { $w.Close() }

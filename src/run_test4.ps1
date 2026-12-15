# run_test4.ps1 - the fourth test (TEST_PLAN_4.md) from download to the pre-registered statistics, in one run.
# The fresh days are fixed by the plan: 9 November - 6 December 2026. The interim look uses 9-11 November and is
# descriptive only (see the plan); the decision is made once, on all available days of the window.
# Nothing is refitted or retrained: every model was frozen before these days were downloaded.
#
# Run from the project folder (only after TEST_PLAN_4.md is committed):
#   interim look:  powershell -ExecutionPolicy Bypass -File src\run_test4.ps1 -Server ubuntu@<server-ip> -From 2026-11-09 -To 2026-11-11
#   final test:    powershell -ExecutionPolicy Bypass -File src\run_test4.ps1 -Server ubuntu@<server-ip> -From 2026-11-12 -To 2026-12-06 -Final
# (-SkipFetch if the download already finished in an earlier run.) The final run downloads the remaining days and
# scores ALL test4 days that are processed (9 Nov - 6 Dec).
# Everything printed is also written to results\test4_run_log.txt. Processing stops at the first error.
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [Parameter(Mandatory = $true)][string]$From,
    [Parameter(Mandatory = $true)][string]$To,
    [switch]$SkipFetch,
    [switch]$Final,
    [string]$Lob = "D:\hawkes + RL\Binance_LOB"
)
$ErrorActionPreference = "Continue"
Set-Location (Join-Path $PSScriptRoot "..")
$Days = @()
for ($d = [datetime]$From; $d -le [datetime]$To; $d = $d.AddDays(1)) { $Days += $d.ToString("yyyy-MM-dd") }
New-Item -ItemType Directory -Force -Path "results" | Out-Null
Start-Transcript -Path "results\test4_run_log.txt" -Append | Out-Null
$t0 = Get-Date
Write-Host "== fourth test, days $From to $To ($($Days.Count) days), final = $Final, started $t0"
Write-Host "== git commit of the code used:"
git log -1 --format="%h %ci %s"
git status --short src config.toml

function Step($label) { Write-Host ""; Write-Host "==== $label  ($(Get-Date -Format HH:mm:ss))" }
function Need($label) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "STOPPED: $label failed (exit code $LASTEXITCODE). Send me results\test4_run_log.txt."
        Stop-Transcript | Out-Null
        exit 1
    }
}

# ---------------------------------------------------------------- 1. download and verify
if (-not $SkipFetch) {
    Step "1/4 download and verify (fetch_days.ps1)"
    powershell -ExecutionPolicy Bypass -File src\data\fetch_days.ps1 -Server $Server -From $From -To $To 2>&1 | Tee-Object -Variable fetchOut
    if (-not ($fetchOut -match "ALL FILES DOWNLOADED AND VERIFIED")) {
        Write-Host "STOPPED: not every file was downloaded and verified (see the summary above). Nothing was processed."
        Stop-Transcript | Out-Null
        exit 1
    }
}

# ---------------------------------------------------------------- 2. processing (same pipeline as every earlier day)
Step "2/4 events and order-book checks (binance_events.py)"
python src\data\binance_events.py --base $Lob --start $From --end $To
Need "binance_events.py"
Step "2/4 deep order book (binance_deep_book.py)"
python src\data\binance_deep_book.py --base $Lob --start $From --end $To
Need "binance_deep_book.py"
foreach ($d in $Days) {
    Step "2/4 signal features from the saved Hawkes model, $d (repair_signal_day.py)"
    python src\signal\repair_signal_day.py --market binance --day $d
    Need "repair_signal_day.py $d"
}
Step "2/4 environment files (build_env_data.py --sets test4)"
python src\env\build_env_data.py --market binance --sets test4
Need "build_env_data.py"
Step "2/4 risk features (risk_features.py)"
python src\signal\risk_features.py --market binance
Need "risk_features.py"
Step "2/4 forecast features (forecast_features.py)"
python src\signal\forecast_features.py --market binance
Need "forecast_features.py"
Step "2/4 volatility forecasts 10/60/300 s (risk_horizons.py)"
python src\signal\risk_horizons.py --market binance
Need "risk_horizons.py"
Step "2/4 student inputs (teacher.py --prepare)"
python src\agents\teacher.py --market binance --prepare
Need "teacher.py --prepare"

# ---------------------------------------------------------------- 3. episodes and pre-registered statistics
Step "3/4 episode list of the test4 days (evaluate.py v6_warm --split test4)"
python src\eval\evaluate.py --market binance --tag v6_warm --split test4
Need "evaluate.py (writes the episodes every later step uses)"
Step "3/4 T2-T4: adaptive Almgren-Chriss, Hawkes vs standard forecast (adaptive_ac.py --split test4)"
python src\eval\adaptive_ac.py --market binance --split test4
Need "adaptive_ac.py"
Step "3/4 T1 (primary) and T5: permutation test, 200 placebos (placebo_permutation.py --splits test4)"
python src\eval\placebo_permutation.py --splits test4 --shuffles 200
Need "placebo_permutation.py"
Step "3/4 T5 (addendum): teacher and students (evaluate.py v7_teacher --teachers --split test4)"
python src\eval\evaluate.py --market binance --tag v7_teacher --teachers --split test4
Need "evaluate.py v7_teacher"

# ---------------------------------------------------------------- 4. summary
Step "4/4 done"
$mins = [math]::Round(((Get-Date) - $t0).TotalMinutes)
if ($Final) { Write-Host "FINAL TEST FINISHED ($mins min): this is the result that decides T1-T5." }
else { Write-Host "INTERIM LOOK FINISHED ($mins min): descriptive only, no decision (TEST_PLAN_4.md)." }
Write-Host "Send me results\test4_run_log.txt"
Stop-Transcript | Out-Null

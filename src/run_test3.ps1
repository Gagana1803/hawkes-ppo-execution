# run_test3.ps1 - the third test (TEST_PLAN_3.md c62f1db, TEST_PLAN_3_ADDENDUM.md d228750,
# TEST_PLAN_3_ADDENDUM_2.md 070f220) from download to the pre-registered tests, in one run.
# The fresh days are fixed by the plan: 3-8 November 2026. Nothing is refitted or retrained: every feature comes
# from the saved models, every model was frozen before these days were downloaded.
#
# Run from the project folder, on or after 9 November (after about 12:00 IST, when Binance has published the
# trades of 8 November and the server's 00:30 UTC job has compressed and checksummed the order book):
#   powershell -ExecutionPolicy Bypass -File src\run_test3.ps1 -Server ubuntu@<server-ip>
# If the download already finished in an earlier run:
#   powershell -ExecutionPolicy Bypass -File src\run_test3.ps1 -Server ubuntu@<server-ip> -SkipFetch
# Everything printed is also written to results\test3_run_log.txt. Processing stops at the first error;
# a failed test is reported and the remaining tests still run.
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [switch]$SkipFetch,
    [string]$Lob = "D:\hawkes + RL\Binance_LOB"
)
$ErrorActionPreference = "Continue"
Set-Location (Join-Path $PSScriptRoot "..")
$From = "2026-11-03"
$To = "2026-11-08"
$Days = @("2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06", "2026-11-07", "2026-11-08")
New-Item -ItemType Directory -Force -Path "results" | Out-Null
Start-Transcript -Path "results\test3_run_log.txt" -Append | Out-Null
$t0 = Get-Date
Write-Host "== third test, days $From to $To, started $t0"
Write-Host "== git commit of the code used:"
git log -1 --format="%h %ci %s"
git status --short src config.toml

function Step($label) { Write-Host ""; Write-Host "==== $label  ($(Get-Date -Format HH:mm:ss))" }
function Need($label) {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "STOPPED: $label failed (exit code $LASTEXITCODE). Send me results\test3_run_log.txt."
        Stop-Transcript | Out-Null
        exit 1
    }
}
$failed = @()
function Check($label) { if ($LASTEXITCODE -ne 0) { $script:failed += $label; Write-Host "FAILED: $label (continuing)" } }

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
Step "2/4 environment files (build_env_data.py --sets test3)"
python src\env\build_env_data.py --market binance --sets test3
Need "build_env_data.py"
Step "2/4 risk features (risk_features.py)"
python src\signal\risk_features.py --market binance
Need "risk_features.py"
Step "2/4 forecast features (forecast_features.py)"
python src\signal\forecast_features.py --market binance
Need "forecast_features.py"
Step "2/4 volatility forecasts 10/60/300 s (risk_horizons.py) - TEST_PLAN_3 H7 lines"
python src\signal\risk_horizons.py --market binance
Need "risk_horizons.py"
Step "2/4 student inputs (teacher.py --prepare)"
python src\agents\teacher.py --market binance --prepare
Need "teacher.py --prepare"

# ---------------------------------------------------------------- 3. pre-registered tests
Step "3/4 H9a/H9b: warm-started agents (evaluate.py v6_warm; also writes the episode list)"
python src\eval\evaluate.py --market binance --tag v6_warm --split test3
Need "evaluate.py v6_warm (writes the episodes every later test uses)"
Step "3/4 H1-H6: volatility-adaptive Almgren-Chriss (adaptive_ac.py)"
python src\eval\adaptive_ac.py --market binance --split test3
Check "adaptive_ac.py"
Step "3/4 S1-S6: teacher and students (evaluate.py v7_teacher --teachers)"
python src\eval\evaluate.py --market binance --tag v7_teacher --teachers --split test3
Check "evaluate.py v7_teacher"
Step "3/4 F1-F6: limit-order fills (fill_analysis.py)"
python src\signal\fill_analysis.py --eval-sets test3 --tag _test3
Check "fill_analysis.py"
Step "3/4 H8: reversal at 10 and 30 s (reversal_analysis.py)"
python src\signal\reversal_analysis.py --market binance --sets train test3 --tag _test3
Check "reversal_analysis.py"

# ---------------------------------------------------------------- 4. summary
Step "4/4 done"
$mins = [math]::Round(((Get-Date) - $t0).TotalMinutes)
if ($failed.Count -eq 0) { Write-Host "ALL STEPS FINISHED ($mins min)" } else { Write-Host "FINISHED WITH $($failed.Count) FAILED TEST(S): $($failed -join ', ') ($mins min)" }
Write-Host "Send me results\test3_run_log.txt"
Stop-Transcript | Out-Null

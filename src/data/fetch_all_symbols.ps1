# fetch_all_symbols.ps1 - download every compressed day of BTCUSDT, ETHUSDT and SOLUSDT from the EC2 collector,
# verify each file against the server's SHA256SUMS.txt, and - only with -Delete - remove from the server
# exactly those files whose local copy matches the server checksum. Without -Delete nothing on the server is touched.
#
# Run from the project folder:
#   download + verify only:
#     powershell -ExecutionPolicy Bypass -File src\data\fetch_all_symbols.ps1 -Server ubuntu@<server-ip>
#   download + verify + delete the verified files on the server:
#     powershell -ExecutionPolicy Bypass -File src\data\fetch_all_symbols.ps1 -Server ubuntu@<server-ip> -Delete
#
# Files already on the PC with a matching checksum are not downloaded again, so the script can be rerun safely.
# Only *.csv.gz files listed in a SHA256SUMS.txt are handled: raw .csv files (the last 2 days, removed by the nightly
# job), today's files and the REST snapshots (.jsonl) are left on the server.
# Local layout: <Lob>\data\... (BTC, same as fetch_days.ps1), <Lob>\ethusdt\data\..., <Lob>\solusdt\data\...
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [string]$Key = (Join-Path $env:USERPROFILE ".ssh\binance-lob-key.pem"),
    [string]$Lob = "D:\hawkes + RL\Binance_LOB",
    [switch]$Delete
)
$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"
$remoteBase = "/home/ubuntu/binance_lob"
$roots = [ordered]@{ "data" = "data"; "ethusdt/data" = "ethusdt\data"; "solusdt/data" = "solusdt\data" }
$subdirs = @("depth10", "diffdepth", "aggtrades", "log")

New-Item -ItemType Directory -Force -Path $Lob | Out-Null
$logDir = Join-Path $Lob "transfer_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir ("fetch_" + (Get-Date).ToString("yyyyMMdd_HHmmss") + ".txt")
function Log($msg) { Write-Host $msg; Add-Content -LiteralPath $logFile -Value $msg }
function Get-Sha($file) { return (Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLower() }

Log "== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  server $Server  local $Lob  delete: $($Delete.IsPresent)"

# ---- 1. list the compressed files on the server and read their checksums
$all = @()
foreach ($r in $roots.Keys) {
    $rRoot = "$remoteBase/$r"
    $lRoot = Join-Path $Lob $roots[$r]
    New-Item -ItemType Directory -Force -Path $lRoot | Out-Null
    $sumsLocal = Join-Path $lRoot "SHA256SUMS_server.txt"
    scp -q -i $Key "${Server}:$rRoot/SHA256SUMS.txt" $sumsLocal
    if ($LASTEXITCODE -ne 0) { Log "!! $r : could not copy SHA256SUMS.txt - this folder is skipped"; continue }
    $sums = @{}
    foreach ($line in Get-Content -LiteralPath $sumsLocal) {
        $p = $line -split "\s+", 2
        if ($p.Count -eq 2) { $sums[$p[1].Trim().TrimStart("*")] = $p[0].ToLower() }
    }
    $dirs = $subdirs | ForEach-Object { "$rRoot/$_" }
    $listing = ssh -i $Key $Server ls -l $dirs 2>$null
    $cur = $null
    foreach ($line in $listing) {
        if ($line -match '^(/\S+):$') { $cur = $Matches[1]; continue }
        $f = $line -split '\s+'
        if ($cur -and $f.Count -ge 9 -and $f[0].StartsWith('-') -and $f[-1].EndsWith('.csv.gz')) {
            $rel = $cur.Substring($rRoot.Length + 1) + "/" + $f[-1]
            $all += [pscustomobject]@{
                Remote   = "$cur/$($f[-1])"
                Rel      = $rel
                Size     = [int64]$f[4]
                Local    = Join-Path $lRoot ($rel -replace '/', '\')
                Expected = $sums[$rel]
                Root     = $r
            }
        }
    }
    Log ("   {0,-14} {1,4} compressed files on the server" -f $r, ($all | Where-Object { $_.Root -eq $r }).Count)
}
if ($all.Count -eq 0) { Log "!! no compressed files found on the server - nothing to do"; exit 1 }

# ---- 2. check free space for what is not on the PC yet
$need = ($all | Where-Object { -not (Test-Path -LiteralPath $_.Local) -or (Get-Item -LiteralPath $_.Local).Length -ne $_.Size } |
         Measure-Object -Property Size -Sum).Sum
if (-not $need) { $need = 0 }
$drive = (Get-Item -LiteralPath $Lob).PSDrive.Name
$free = (Get-PSDrive $drive).Free
Log ("   to download: {0:N1} GB   free on {1}: {2:N1} GB" -f ($need / 1GB), $drive, ($free / 1GB))
if ($free -lt $need + 5GB) { Log "!! not enough free space (need the download plus 5 GB spare) - stopped, nothing deleted"; exit 1 }

# ---- 3. download and verify
$verified = @(); $failed = @(); $noSum = @(); $got = 0; $i = 0
foreach ($x in $all) {
    $i++
    if (-not $x.Expected) { $noSum += $x; Log "-- no checksum on the server, left alone: $($x.Remote)"; continue }
    $ok = (Test-Path -LiteralPath $x.Local) -and ((Get-Sha $x.Local) -eq $x.Expected)
    $tries = 0
    while (-not $ok -and $tries -lt 2) {
        $tries++
        New-Item -ItemType Directory -Force -Path (Split-Path $x.Local) | Out-Null
        Write-Host ("   [{0}/{1}] downloading {2} ({3:N0} MB)" -f $i, $all.Count, $x.Rel, ($x.Size / 1MB))
        scp -q -i $Key "${Server}:$($x.Remote)" $x.Local
        $ok = ($LASTEXITCODE -eq 0) -and (Test-Path -LiteralPath $x.Local) -and ((Get-Sha $x.Local) -eq $x.Expected)
        if ($ok) { $got += $x.Size } else { Remove-Item -LiteralPath $x.Local -ErrorAction SilentlyContinue }
    }
    if ($ok) { $verified += $x } else { $failed += $x; Log "!! FAILED (checksum or copy): $($x.Remote)" }
}
Log ("   verified on the PC: {0} files   downloaded now: {1:N1} GB   failed: {2}   without checksum: {3}" -f `
     $verified.Count, ($got / 1GB), $failed.Count, $noSum.Count)

# ---- 4. delete on the server only the files whose local copy matched the server checksum
if ($Delete) {
    if ($verified.Count -eq 0) { Log "   nothing verified - nothing deleted" }
    $deleted = 0
    for ($k = 0; $k -lt $verified.Count; $k += 40) {
        $batch = $verified[$k..([Math]::Min($k + 39, $verified.Count - 1))]
        $paths = $batch | ForEach-Object { $_.Remote }
        ssh -i $Key $Server rm $paths
        if ($LASTEXITCODE -eq 0) {
            foreach ($x in $batch) { Add-Content -LiteralPath $logFile -Value "deleted on server (sha256 $($x.Expected)): $($x.Remote)" }
            $deleted += $batch.Count
        } else { Log "!! rm reported an error for a batch starting with $($paths[0]) - check the log and rerun" }
    }
    Log "   deleted on the server: $deleted files"
    $df = ssh -i $Key $Server df -h /
    Log "   server disk now: $($df[-1])"
} else {
    Log "   nothing deleted on the server (rerun with -Delete to remove the verified files)"
}
Log "   log: $logFile"

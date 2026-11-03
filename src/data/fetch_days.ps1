# fetch_days.ps1 - download the BTCUSDT data of the given days and verify every file. Nothing is processed.
#   order book (depth10, diffdepth): from the EC2 collector, checked against the server's SHA256SUMS.txt
#   trades (aggTrades):              from data.binance.vision, checked against Binance's .CHECKSUM files
# Files that are already here and verified are skipped, so the script can be rerun safely.
#
# Run from the project folder (use the same server address as in your ssh command):
#   powershell -ExecutionPolicy Bypass -File src\data\fetch_days.ps1 -Server ubuntu@YOUR-SERVER -From 2026-10-27 -To 2026-11-02
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [string]$From = "2026-10-27",
    [string]$To = "2026-11-02",
    [string]$Key = (Join-Path $env:USERPROFILE ".ssh\binance-lob-key.pem"),
    [string]$Lob = "D:\hawkes + RL\Binance_LOB"
)
$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"
$remote = "/home/ubuntu/binance_lob/data"
$data = Join-Path $Lob "data"
$agg = Join-Path $Lob "archive\aggTrades"
foreach ($d in @((Join-Path $data "depth10"), (Join-Path $data "diffdepth"), $agg)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

$days = @()
$t = [datetime]::ParseExact($From, "yyyy-MM-dd", $null)
$end = [datetime]::ParseExact($To, "yyyy-MM-dd", $null)
while ($t -le $end) { $days += $t.ToString("yyyy-MM-dd"); $t = $t.AddDays(1) }
Write-Host "days: $($days -join ', ')"

# server checksums (written by compress_days.sh after each archive was verified)
$sumsFile = Join-Path $data "SHA256SUMS_server.txt"
scp -i $Key "${Server}:$remote/SHA256SUMS.txt" $sumsFile
if ($LASTEXITCODE -ne 0) { throw "could not copy SHA256SUMS.txt from the server" }
$sums = @{}
foreach ($line in Get-Content $sumsFile) {
    $p = $line -split "\s+", 2
    if ($p.Count -eq 2) { $sums[$p[1].Trim().TrimStart("*")] = $p[0].ToLower() }
}

function Test-Hash($file, $expected) {
    if (-not (Test-Path $file)) { return $false }
    return ((Get-FileHash -Algorithm SHA256 $file).Hash.ToLower() -eq $expected)
}

$report = @()
foreach ($d in $days) {
    foreach ($kind in @("depth10", "diffdepth")) {
        $rel = "$kind/BTCUSDT_${kind}_$d.csv.gz"
        $dst = Join-Path $data ($rel -replace "/", "\")
        if (-not $sums.ContainsKey($rel)) { $report += "$d $kind : NOT ON SERVER YET (not compressed/verified there)"; continue }
        if (-not (Test-Hash $dst $sums[$rel])) {
            Write-Host "downloading $rel ..."
            scp -i $Key "${Server}:$remote/$rel" $dst
            if ($LASTEXITCODE -ne 0) { $report += "$d $kind : DOWNLOAD FAILED"; continue }
        }
        $ok = Test-Hash $dst $sums[$rel]
        $mb = [math]::Round((Get-Item $dst).Length / 1MB, 1)
        $report += "$d $kind : " + $(if ($ok) { "ok ($mb MB, checksum verified)" } else { "CHECKSUM MISMATCH" })
    }
    $name = "BTCUSDT-aggTrades-$d.zip"
    $url = "https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/$name"
    $zip = Join-Path $agg $name
    try {
        Invoke-WebRequest -Uri "$url.CHECKSUM" -OutFile "$zip.CHECKSUM" -UseBasicParsing -ErrorAction Stop
        $exp = ((Get-Content "$zip.CHECKSUM" -Raw) -split "\s+")[0].ToLower()
        if (-not (Test-Hash $zip $exp)) { Write-Host "downloading $name ..."; Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing -ErrorAction Stop }
        $ok = Test-Hash $zip $exp
        $mb = [math]::Round((Get-Item $zip).Length / 1MB, 1)
        $report += "$d aggTrades : " + $(if ($ok) { "ok ($mb MB, checksum verified)" } else { "CHECKSUM MISMATCH" })
    } catch { $report += "$d aggTrades : NOT AVAILABLE ($($_.Exception.Message))" }
}

# local record of what was fetched
$list = Join-Path $data ("SHA256SUMS_" + $From + "_" + $To + ".txt")
$days | ForEach-Object { foreach ($k in @("depth10", "diffdepth")) { $r = "$k/BTCUSDT_${k}_$_.csv.gz"; if ($sums.ContainsKey($r)) { "$($sums[$r])  $r" } } } | Set-Content $list
Write-Host ""
Write-Host "================ summary ================"
$report | ForEach-Object { Write-Host $_ }
$bad = @($report | Where-Object { $_ -notmatch ": ok" })
Write-Host ""
if ($bad.Count -eq 0) { Write-Host "ALL FILES DOWNLOADED AND VERIFIED" } else { Write-Host "$($bad.Count) PROBLEM(S) - send me this summary" }

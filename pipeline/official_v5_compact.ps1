param([int]$WaitPid, [Parameter(Mandatory)][string]$DocumentPython)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$env:PYTHONUTF8 = '1'
if ($WaitPid) { Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue }
$cpu = Join-Path $root '.venv-eval/Scripts/python.exe'
$python = Join-Path $root '.venv/Scripts/python.exe'
& $cpu -u pipeline/accept_v5_compact.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$accepted = Get-Content results/v5_compact_acceptance.json -Raw | ConvertFrom-Json
if ($accepted.status -ne 'locally_accepted') { exit 0 }
$receipt = Get-ChildItem results -Filter 'submission_*.json' | Where-Object {
    $attempt = Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json
    $attempt.sha256.'model.pt' -eq $accepted.sha256.'model.pt' -and
        $attempt.sha256.'model.py' -eq $accepted.sha256.'model.py'
} | Select-Object -First 1
if ($receipt) {
    $record = $receipt.FullName
} else {
    & $python -u pipeline/submit.py submission/v5_profiles/compact | Tee-Object -Variable submitted
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $entry = $submitted | Where-Object { $_ -like 'RECORD *' } | Select-Object -Last 1
    if (-not $entry) { throw 'No course submission receipt was written' }
    $record = $entry.Substring(7)
}
& $python -u pipeline/track_v5_official.py $record
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& powershell.exe -NoProfile -File pipeline/finish_v5_docs.ps1 -DocumentPython $DocumentPython
exit $LASTEXITCODE

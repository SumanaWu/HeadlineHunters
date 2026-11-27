param([int]$FreezePid, [int]$FollowupPid)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$env:PYTHONUTF8 = '1'
$python = Join-Path $root '.venv\Scripts\python.exe'

& $python -u pipeline/prepare_v5_b_candidate.py --wait-pid $FreezePid --wait-pid $FollowupPid
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$acceptance = Get-Content results/v5_batch_b_acceptance.json -Raw | ConvertFrom-Json
if ($acceptance.status -ne 'locally_accepted') { exit 0 }

$existing = Get-ChildItem results -Filter 'submission_*.json' | ForEach-Object {
    Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json
} | Where-Object {
    $_.directory -like '*v5_batch_b_coverage' -and $_.sha256.'model.pt' -eq $acceptance.sha256.'model.pt'
}
if ($existing) { throw 'The B package already has an external submission record. Check course status.' }
$official = Get-Content results/v5_official.json -Raw | ConvertFrom-Json
$scored = @($official.PSObject.Properties | Where-Object { $_.Value.status -eq 'complete' })
if ($scored.Count -ne 2 -or @($scored | Where-Object { $_.Value.target_met }).Count -ne 0) { exit 0 }

& $python -u pipeline/submit.py submission/v5_batch_b_coverage | Tee-Object -Variable submitted
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$entry = $submitted | Where-Object { $_ -like 'RECORD *' } | Select-Object -Last 1
if (-not $entry) { throw 'No course submission record returned' }
& $python -u pipeline/track_v5_official.py ($entry.Substring(7))
exit $LASTEXITCODE

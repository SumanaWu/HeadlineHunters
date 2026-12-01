param([int]$WaitPid)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
if ($WaitPid) { Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue }

$cpu = Join-Path $root '.venv-eval\Scripts\python.exe'
$gpu = Join-Path $root '.venv\Scripts\python.exe'
$failures = @()
& $cpu -u pipeline/profile_v5_cascade.py
if ($LASTEXITCODE -ne 0) { $failures += 'confidence cascade' }
& $cpu -u pipeline/profile_v5_compact.py
if ($LASTEXITCODE -ne 0) { $failures += 'compact index' }
& $gpu -u pipeline/run_v5_ablations.py
if ($LASTEXITCODE -ne 0) { $failures += 'training ablations' }
if ($failures.Count) { throw "Unfinished stages: $($failures -join ', ')" }

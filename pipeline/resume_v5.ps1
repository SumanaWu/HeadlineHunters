$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$python = Join-Path $root '.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'

& $python -u (Join-Path $PSScriptRoot 'run_v5.py')
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

& $python -u (Join-Path $PSScriptRoot 'finish_v5_local.py')
exit $LASTEXITCODE

param([Parameter(Mandatory)][string]$DocumentPython, [int]$WaitPid)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$env:PYTHONUTF8 = '1'
if ($WaitPid) { Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue }
$powershell = Join-Path $PSHOME 'powershell.exe'
& $powershell -NoProfile -File pipeline/refresh_v5_report.ps1 -DocumentPython $DocumentPython
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& .venv\Scripts\python.exe -u pipeline/finalize_v5_docs.py
exit $LASTEXITCODE

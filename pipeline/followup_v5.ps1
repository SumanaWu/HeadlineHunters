$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'

$cpuPython = Join-Path $root '.venv-eval\Scripts\python.exe'
$gpuPython = Join-Path $root '.venv\Scripts\python.exe'
$script = Join-Path $PSScriptRoot 'followup_v5.py'

& $cpuPython -u $script dataset
$datasetExit = $LASTEXITCODE
& $cpuPython -u $script speed
$speedExit = $LASTEXITCODE
& $gpuPython -u $script training
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($speedExit -ne 0) { exit $speedExit }
exit $datasetExit

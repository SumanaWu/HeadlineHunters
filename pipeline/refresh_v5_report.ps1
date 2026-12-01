param([Parameter(Mandatory)][string]$DocumentPython, [int]$WaitPid)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$env:PYTHONUTF8 = '1'
if ($WaitPid) {
    Wait-Process -Id $WaitPid -ErrorAction SilentlyContinue
    $official = Get-Content results/v5_official.json -Raw | ConvertFrom-Json
    $batchB = $official.PSObject.Properties | Where-Object {
        $_.Value.candidate -like '*v5_batch_b_coverage' -and $_.Value.status -eq 'complete'
    }
    if (-not $batchB) { exit 0 }
}

$folder = Join-Path $root 'tmp\v5_latex_report'
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$source = Join-Path $folder 'Project_B_Report_DRAFT.tex'
$pdf = Join-Path $folder 'Project_B_Report_DRAFT.pdf'
& $DocumentPython pipeline/build_v5_latex_report.py $folder
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Push-Location -LiteralPath $folder
try {
    tectonic --only-cached --keep-logs Project_B_Report_DRAFT.tex
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally { Pop-Location }
$verify = @'
import json, sys
from pathlib import Path
from pypdf import PdfReader
pdf = PdfReader(sys.argv[1])
history = json.loads(Path('results/v5_official.json').read_text(encoding='utf-8'))
best = max(row['Accuracy'] for row in history.values() if row['status'] == 'complete')
assert len(pdf.pages) == 5
words = ' '.join(pdf.pages[4].extract_text().split())
assert f'{best*100:.4f}%' in words and '75.50%' in words
assert 'These achievements have effectively guided the model fine-tuning.' in words
'@
$verify | & $DocumentPython - $pdf
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Copy-Item -LiteralPath $source -Destination 'output/report/Project_B_Report_DRAFT.tex' -Force
Copy-Item -LiteralPath $pdf -Destination 'output/report/Project_B_Report_DRAFT.pdf' -Force
Copy-Item -LiteralPath (Join-Path $folder 'v5_official_accuracy.png') -Destination 'output/report/v5_official_accuracy.png' -Force

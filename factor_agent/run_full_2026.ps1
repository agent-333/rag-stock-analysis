# Full-year 2026 KOSPI Unstructured Feature Pipeline + Quality Report Runner (2026-01-02 ~ 2026-12-09)
# factor_agent 폴더에서 실행합니다. 자료 위치는 .env 의 DATA_DIR(공유 드라이브) 에서 읽습니다. 먼저 `uv sync` 로 .venv 를 만듭니다.

$ErrorActionPreference = "Stop"
$AgentDir = $PSScriptRoot
$Py = "$AgentDir\.venv\Scripts\python.exe"
$OutDir = "$AgentDir\outputs\full_2026_v11"

Set-Location "$AgentDir\structuring"

Write-Host "=== [1/2] Preparing full 2026 corpus (2026-01-02 ~ 2026-12-09) ===" -ForegroundColor Cyan
& $Py -u -m pipeline.cli prepare `
  --from 2026-01-02 --to 2026-12-09 `
  --out-dir $OutDir

Write-Host "=== [2/2] Building 2026 full-year Feature Quality Report & deterministic tables ===" -ForegroundColor Cyan
& $Py -u -m pipeline.cli build `
  --out-dir $OutDir `
  --llm-mode none

Write-Host ""
Write-Host "=== DONE! Opening 2026 Feature Quality Report ===" -ForegroundColor Green
Write-Host "Report : $OutDir\qa_report.html"
Write-Host "Head   : $OutDir\daily_kospi_head.parquet"
Write-Host "Raw    : $OutDir\daily_kospi_unstructured.json"
Start-Process "$OutDir\qa_report.html"

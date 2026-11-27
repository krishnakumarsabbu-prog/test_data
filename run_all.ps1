<#
.SYNOPSIS
    Runs the complete Outlier Flow Detection pipeline, tests, and optional FastAPI / Streamlit UI.
.EXAMPLE
    .\run_all.ps1
    .\run_all.ps1 -RegenerateData
    .\run_all.ps1 -Dashboard
    .\run_all.ps1 -Serve
#>
param(
    [switch]$RegenerateData,
    [switch]$Serve,
    [switch]$Dashboard,
    [int]$Port = 8080,
    [int]$DashboardPort = 8501
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if ($RegenerateData) {
    Write-Host "`n[1/3] Generating synthetic 3-lens datasets..." -ForegroundColor Cyan
    py generate_threelens.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "`n[1/3] Using existing CSV datasets (pass -RegenerateData to rebuild)." -ForegroundColor DarkGray
}

Write-Host "`n[2/3] Running causal predictive & statistical pipeline..." -ForegroundColor Cyan
py analyze_threelens.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n[3/3] Running automated test suite..." -ForegroundColor Cyan
py -m pytest tests -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nAll outputs generated in: $PSScriptRoot" -ForegroundColor Green
Write-Host "  - threelens_analysis.xlsx"
Write-Host "  - threelens_analysis.png"
Write-Host "  - executive_summary.json"
Write-Host "  - model_artifact.pkl"

if ($Dashboard) {
    Write-Host "`nStarting Streamlit Executive & Behavior-Graph UI on http://127.0.0.1:$DashboardPort ..." -ForegroundColor Cyan
    py -m streamlit run dashboard.py --server.port $DashboardPort
}

if ($Serve) {
    Write-Host "`nStarting FastAPI real-time scoring service on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
    Write-Host "Swagger docs: http://127.0.0.1:$Port/docs" -ForegroundColor Yellow
    py -m uvicorn outlier_flow.service:app --host 127.0.0.1 --port $Port
}

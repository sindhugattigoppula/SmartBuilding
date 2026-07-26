# run_demo.ps1

if (Test-Path ".\.venv\Scripts\Activate.ps1") {
    & ".\.venv\Scripts\Activate.ps1"
}

$env:PYTHONPATH = "."

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Honeywell Eco-Loop Building Agents - Live Demo" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "Starting Parallel Simulation..." -ForegroundColor Green

Start-Process powershell `
    -ArgumentList @(
        "-NoExit",
        "-Command",
        "cd '$PWD'; `$env:PYTHONPATH='.'; python -m scripts.run_parallel"
    )

Start-Sleep -Seconds 3

Write-Host "Starting Dashboard..." -ForegroundColor Green

Start-Process powershell `
    -ArgumentList @(
        "-NoExit",
        "-Command",
        "cd '$PWD'; `$env:PYTHONPATH='.'; streamlit run src/dashboard/app_pro.py"
    )

Write-Host ""
Write-Host "Live BMS Demo started successfully." -ForegroundColor Yellow
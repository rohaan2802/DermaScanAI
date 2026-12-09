# DermaScanAI - start the app locally on http://localhost:7860 (run setup_local.ps1 first)
param([int]$Port = 7860)
$root = Split-Path -Parent $PSScriptRoot
$backend = Join-Path $root "backend"
$vpy = Join-Path $backend ".venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) { Write-Host "Run scripts\setup_local.ps1 first." -ForegroundColor Red; exit 1 }
$env:DERMA_DB = Join-Path $backend "reports.db"
$w = Join-Path $backend "weights"
if (-not (Test-Path (Join-Path $w "model.onnx"))) {
    & $vpy -c "import torch" 2>$null
    if ($LASTEXITCODE -ne 0) {
        # model.pt alone needs torch; without model.onnx and torch, start in demo mode instead of failing
        Write-Host "model.onnx not found (and torch not installed): starting in DEMO mode (no screening result)." -ForegroundColor Yellow
        $env:DERMA_WEIGHTS = Join-Path $w "not-installed.pt"
    }
}
Push-Location $backend
try { & $vpy -m uvicorn app.main:app --host 127.0.0.1 --port $Port } finally { Pop-Location }

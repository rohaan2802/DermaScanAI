# DermaScanAI - one-click local demo (used by START_DEMO.bat)
# First run: creates backend\.venv and installs the runtime packages.
# Needs the trained model in backend\weights (model.onnx + head.npz, or model.pt plus torch to export them).
# Starts the app on the first free port from 8000, waits until the model is loaded and opens the browser.
# Press Ctrl+C in this window to stop the server.
param([int]$Port = 8000, [switch]$NoBrowser)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$backend = Join-Path $root "backend"
$weights = Join-Path $backend "weights"
$vpy = Join-Path $backend ".venv\Scripts\python.exe"

function Fail($msg) {
    Write-Host ""
    Write-Host $msg -ForegroundColor Red
    exit 1
}

Write-Host "DermaScanAI local demo" -ForegroundColor Cyan

# 1. Python environment
if (-not (Test-Path $vpy)) {
    $hasPy = $false
    foreach ($c in @("py", "python")) {
        if (Get-Command $c -ErrorAction SilentlyContinue) { $hasPy = $true; break }
    }
    if (-not $hasPy) {
        Fail "Python was not found. Install Python 3.12 from https://www.python.org/downloads/ (tick 'Add python.exe to PATH' and 'py launcher'), then double-click START_DEMO.bat again."
    }
    Write-Host "First run: setting up the Python environment (needs internet, a few minutes)..." -ForegroundColor Yellow
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "setup_local.ps1")
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $vpy)) { Fail "Setup failed. Read the messages above, fix the problem and run START_DEMO.bat again." }
}
& $vpy -c "import fastapi, uvicorn, cv2, onnxruntime, multipart" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Some packages are missing, installing them..." -ForegroundColor Yellow
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "setup_local.ps1")
    & $vpy -c "import fastapi, uvicorn, cv2, onnxruntime, multipart" 2>$null
    if ($LASTEXITCODE -ne 0) { Fail "The Python packages could not be installed. Check the internet connection and run START_DEMO.bat again." }
}

# 2. Trained model (the demo must not run in demo mode)
$onnx = Join-Path $weights "model.onnx"
$head = Join-Path $weights "head.npz"
$pt = Join-Path $weights "model.pt"
if (-not ((Test-Path $onnx) -and (Test-Path $head)) -and -not (Test-Path $pt)) {
    Write-Host "Model files not found, downloading model.onnx and head.npz from the GitHub Release (about 111 MB)..." -ForegroundColor Yellow
    & $vpy (Join-Path $PSScriptRoot "fetch_weights.py")
}
if (-not ((Test-Path $onnx) -and (Test-Path $head))) {
    if (Test-Path $pt) {
        & $vpy -c "import torch, timm, onnx" 2>$null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Exporting model.onnx and head.npz from model.pt..." -ForegroundColor Yellow
            Push-Location $backend
            try { & $vpy tools\export_onnx.py weights\model.pt } finally { Pop-Location }
        }
    }
    if (-not ((Test-Path $onnx) -and (Test-Path $head))) {
        Fail ("The trained model is missing. Put model.onnx and head.npz (GitHub Release models-v1 or the team folder) in:`n  $weights`n" +
              "or install the export tools with: powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1 -Dev")
    }
}

# 3. Free port
function Test-PortFree($p) {
    try {
        $l = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, $p)
        $l.Start(); $l.Stop(); return $true
    } catch { return $false }
}
while (-not (Test-PortFree $Port)) { $Port++ }
$url = "http://127.0.0.1:$Port"

# 4. Start the server
$env:DERMA_DB = Join-Path $backend "reports.db"
$env:DERMA_BACKEND = "onnx"
Remove-Item Env:DERMA_WEIGHTS -ErrorAction SilentlyContinue
Write-Host "Starting the server on $url ..."
$proc = Start-Process -FilePath $vpy -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$Port") `
    -WorkingDirectory $backend -NoNewWindow -PassThru
try {
    $health = $null
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 1
        if ($proc.HasExited) { Fail "The server stopped while starting (exit code $($proc.ExitCode)). See the messages above." }
        try { $health = Invoke-RestMethod -Uri "$url/api/health" -TimeoutSec 5; if ($health) { break } } catch { }
    }
    if (-not $health) { Fail "The server did not answer within 90 seconds." }
    if (-not $health.trained) { Fail "The server started without the trained model (demo mode). Check the files in $weights." }
    Write-Host ""
    Write-Host "Ready: model $($health.model), enhancement $($health.enhancement)." -ForegroundColor Green
    Write-Host "Open $url in the browser. Demo photos are in web_app\demo_images." -ForegroundColor Green
    Write-Host "Press Ctrl+C to stop." -ForegroundColor Green
    if (-not $NoBrowser) { Start-Process $url }
    Wait-Process -Id $proc.Id
} finally {
    if (-not $proc.HasExited) {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        Write-Host "Server stopped."
    }
}

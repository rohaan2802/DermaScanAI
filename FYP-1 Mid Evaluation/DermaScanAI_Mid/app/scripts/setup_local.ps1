# DermaScanAI - local setup on Windows (PowerShell 5.1+)
# Creates backend\.venv and installs the runtime packages (ONNX Runtime, no torch).
#   -Dev  also installs torch (CPU), pytest and ruff so the tests can run.
param([switch]$Dev)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$backend = Join-Path $root "backend"
$venv = Join-Path $backend ".venv"

# Python 3.12 is what CI and Docker use. 3.10-3.13 work as they are; on 3.14+ the numpy pin is relaxed
# (numpy<2.3 has no wheels for 3.14), see below.
$exe = $null; $pre = @()
foreach ($v in "3.12", "3.13", "3.11", "3.10", "3.14") {
    try { & py "-$v" -c "import sys" 2>$null | Out-Null; if ($LASTEXITCODE -eq 0) { $exe = "py"; $pre = @("-$v"); break } } catch { }
}
if (-not $exe) {
    try { $ver = & python -c "import sys;print('%d.%d' % sys.version_info[:2])" 2>$null } catch { $ver = "" }
    if ($ver -match '^3\.(1[0-9])$') { $exe = "python" }
}
if (-not $exe) {
    Write-Host "Python 3.10+ not found. Install Python 3.12 from python.org (tick 'py launcher'), then run this again." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
    & $exe @pre -m venv $venv
    if ($LASTEXITCODE -ne 0) { Write-Host "venv creation failed" -ForegroundColor Red; exit 1 }
}
$vpy = Join-Path $venv "Scripts\python.exe"
$pyver = & $vpy -c "import sys;print('%d.%d' % sys.version_info[:2])"
Write-Host "Using Python $pyver in $venv"
function Check($what) { if ($LASTEXITCODE -ne 0) { Write-Host "$what failed (exit $LASTEXITCODE)" -ForegroundColor Red; exit 1 } }

# requirement files; on Python 3.14+ use copies with numpy>=2.3 instead of numpy<2.3
$req = Join-Path $backend "requirements.txt"; $reqDev = Join-Path $backend "requirements-dev.txt"
if ([version]$pyver -ge [version]"3.14") {
    Write-Host "Python $($pyver): using numpy>=2.3 (numpy<2.3 has no wheels for this Python). CI/Docker stay on 3.12." -ForegroundColor Yellow
    $tmp = Join-Path $env:TEMP "dermascanai_req"; New-Item -ItemType Directory -Force $tmp | Out-Null
    foreach ($f in "requirements.txt", "requirements-dev.txt", "requirements-torch.txt") {
        (Get-Content (Join-Path $backend $f)) -replace '^numpy<2\.3$', 'numpy>=2.3' | Set-Content (Join-Path $tmp $f)
    }
    $req = Join-Path $tmp "requirements.txt"; $reqDev = Join-Path $tmp "requirements-dev.txt"
}

& $vpy -m pip install --upgrade pip
& $vpy -m pip install -r $req; Check "runtime install"
if ($Dev) {
    & $vpy -m pip install torch --index-url https://download.pytorch.org/whl/cpu; Check "torch install"
    & $vpy -m pip install -r $reqDev; Check "dev install"
}

$w = Join-Path $backend "weights"
if (-not ((Test-Path (Join-Path $w "model.onnx")) -and (Test-Path (Join-Path $w "head.npz")))) {
    Write-Host "Model files missing: put model.onnx and head.npz in $w (GitHub Release models-v1 or the team folder)." -ForegroundColor Yellow
    Write-Host "Without them the app runs in demo mode (no screening result)." -ForegroundColor Yellow
}
Write-Host "Done. Start the app with: powershell -ExecutionPolicy Bypass -File scripts\run_local.ps1" -ForegroundColor Green

@echo off
rem DermaScanAI FINAL - local PyTorch ImageEncoder (NOT Render). Port 8011.
rem Also: run_final_onnx.bat  (ONNX / free-tier, port 8010)
setlocal EnableDelayedExpansion
cd /d "%~dp0final_model" || exit /b 1
set "VENV=%CD%\.export-venv"
set "PY=%VENV%\Scripts\python.exe"
set "PIP=%VENV%\Scripts\pip.exe"
set "PORT=8011"
set "URL=http://127.0.0.1:!PORT!"
set "LOG=%CD%\reports\pytorch_web.log"
set "ERR=%CD%\reports\pytorch_web.err.log"

if not exist "%PY%" (
  echo Creating venv...
  py -3.12 -m venv "%VENV%" || python -m venv "%VENV%" || exit /b 1
)

if not exist "%CD%\reports" mkdir "%CD%\reports"

echo Ensuring PyTorch web deps (first run can take a few minutes)...
"%PIP%" install -q "fastapi>=0.110" "uvicorn>=0.29" "numpy<2.3" "opencv-python-headless>=4.8,<5" "pillow>=10" "torch" "timm" "transformers>=4.40" "huggingface_hub" "safetensors" || (
  echo pip install failed
  pause
  exit /b 1
)

rem Force torch encoder; do NOT use ONNX even if encoder.onnx exists.
set "DERMASCAN_HOME=%CD%"
set "DERMASCAN_ENCODER=torch"
set "DERMASCAN_ONNX_ONLY=0"
set "DERMASCAN_LOW_MEM=0"
set "DERMASCAN_OFFLINE=1"
set "HF_HUB_OFFLINE=1"
set "HF_HOME=%CD%\model_cache"
set "PYTHONPATH=%CD%\src"

if not exist "%CD%\model_cache\hub\models--Anwarkh1--Skin_Cancer-Image_Classification" (
  echo.
  echo WARNING: local HF cache not found at model_cache\
  echo PyTorch encoder needs Anwarkh1/Skin_Cancer-Image_Classification cached offline.
  echo.
)

for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":!PORT! .*LISTENING"') do (
  echo Stopping old process on !PORT! PID %%p
  taskkill /F /PID %%p >nul 2>&1
)

echo.
echo Starting FINAL PyTorch server on !URL!
echo Log: !LOG!
echo Waiting for model ready (often 15-40s)...
echo.

if exist "!LOG!" del /q "!LOG!" >nul 2>&1
if exist "!ERR!" del /q "!ERR!" >nul 2>&1

start "DermaScanAI-FINAL-PYTORCH" /MIN cmd /c ""%PY%" -m dermascan.cli web --host 127.0.0.1 --port !PORT! >"!LOG!" 2>"!ERR!""

set /a n=0
:wait
set /a n+=1
if !n! gtr 120 (
  echo.
  echo Timed out waiting for ready.
  echo --- last error log ---
  if exist "!ERR!" type "!ERR!"
  echo --- last out log ---
  if exist "!LOG!" type "!LOG!"
  echo.
  echo Open !URL! manually if the window is still loading.
  goto hold
)
timeout /t 1 /nobreak >nul
powershell -NoProfile -Command "try { $h=Invoke-RestMethod '!URL!/api/health' -TimeoutSec 2; if($h.ready -eq $true){exit 0}; if($h.error){exit 3}; exit 2 } catch { exit 1 }"
if !errorlevel! equ 0 goto open
if !errorlevel! equ 3 (
  echo Model failed to load. See !ERR!
  if exist "!ERR!" type "!ERR!"
  goto hold
)
if !errorlevel! equ 2 (
  if !n! equ 1 echo Model loading...
  if !n! equ 15 echo Still loading torch encoder...
  if !n! equ 40 echo Still loading...
  goto wait
)
goto wait

:open
echo Ready. Opening !URL!
start "" "!URL!"
echo.
echo Keep this window open. Close the minimized DermaScanAI-FINAL-PYTORCH window to stop.
:hold
pause
exit /b 0
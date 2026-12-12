@echo off
rem DermaScanAI FINAL - ONNX Runtime (Render path). Port 8010. Also: run_final_pytorch.bat
rem Mid PWA: web_app\run_app.bat
setlocal EnableDelayedExpansion
cd /d "%~dp0final_model" || exit /b 1
set "VENV=%CD%\.export-venv"
set "PY=%VENV%\Scripts\python.exe"
set "PIP=%VENV%\Scripts\pip.exe"
set "PORT=8010"
set "URL=http://127.0.0.1:!PORT!"

if /i "%~1"=="test" (
  set "DERMASCAN_HOME=%CD%"
  set "PYTHONPATH=%CD%\src"
  "%PY%" -m pytest -q
  exit /b %errorlevel%
)

if not exist "models\encoder.int8.onnx" if not exist "models\encoder.onnx" (
  echo Missing models\encoder.int8.onnx or encoder.onnx
  pause
  exit /b 1
)
if not exist "%PY%" (
  echo Creating venv...
  py -3.12 -m venv "%VENV%" || python -m venv "%VENV%" || exit /b 1
)

echo Ensuring deps...
"%PIP%" install -q "fastapi>=0.110" "uvicorn>=0.29" "onnxruntime>=1.17" "numpy<2.3" "opencv-python-headless>=4.8,<5" "pillow>=10" || exit /b 1

set "DERMASCAN_HOME=%CD%"
set "DERMASCAN_ONNX_ONLY=1"
set "DERMASCAN_ENCODER=onnx"
set "DERMASCAN_LOW_MEM=1"
set "PYTHONPATH=%CD%\src"

rem Free port if a stale Final server is stuck
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":!PORT! .*LISTENING"') do (
  echo Stopping old process on !PORT! PID %%p
  taskkill /F /PID %%p >nul 2>&1
)

echo.
echo Starting FINAL ONNX server on !URL!
echo Waiting until model is ready before opening the browser...
echo.

start "DermaScanAI-FINAL-ONNX" /MIN "%PY%" -m dermascan.cli web --host 127.0.0.1 --port !PORT!

set /a n=0
:wait
set /a n+=1
if !n! gtr 90 (
  echo Timed out waiting for ready. Open !URL! manually.
  goto hold
)
timeout /t 1 /nobreak >nul
powershell -NoProfile -Command ^
  "try { $h=Invoke-RestMethod '!URL!/api/health' -TimeoutSec 2; if($h.ready -eq $true){exit 0}else{exit 2} } catch { exit 1 }"
if !errorlevel! equ 0 goto open
if !errorlevel! equ 2 (
  rem server up but model still loading
  if !n! equ 1 echo Model loading...
  goto wait
)
goto wait

:open
echo Ready. Opening !URL!
start "" "!URL!"
echo.
echo Keep this window open. Close minimized DermaScanAI-FINAL-ONNX to stop.
:hold
pause
exit /b 0

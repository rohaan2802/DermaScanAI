@echo off
rem DermaScanAI FINAL web ONLY (Render-like UI: Choose photo / Screen / History).
rem Mid PWA (camera/Urdu): web_app\run_app.bat
setlocal EnableDelayedExpansion
set "ROOT=%~dp0"
set "FINAL=%ROOT%final_model"
set "VENV=%FINAL%\.export-venv"
set "PY=%VENV%\Scripts\python.exe"
set "PIP=%VENV%\Scripts\pip.exe"
set "PORT=8010"

if /i "%~1"=="test" goto final_test
if /i "%~1"=="mid" (
  echo Mid PWA is: web_app\run_app.bat
  pause
  exit /b 1
)

title DermaScanAI FINAL web :%PORT%
cd /d "%FINAL%" || goto fail

if not exist "models\encoder.onnx" (
  echo [Final] models\encoder.onnx missing.
  echo Copy encoder.onnx into final_model\models\
  pause
  exit /b 1
)

if not exist "%PY%" (
  echo [Final] creating venv...
  py -3.12 -m venv "%VENV%" 2>nul || python -m venv "%VENV%" || goto fail
)

"%PIP%" install -q "fastapi>=0.110" "uvicorn>=0.29" "onnxruntime>=1.17" "numpy^<2.3" "opencv-python-headless>=4.8,^<5" "pillow>=10" || goto fail

set "DERMASCAN_HOME=%FINAL%"
set "DERMASCAN_ONNX_ONLY=1"
set "PYTHONPATH=%FINAL%\src"

echo.
echo ============================================
echo   FINAL interface  http://127.0.0.1:%PORT%/
echo   (NOT Mid camera/Urdu PWA)
echo   Mid record:  web_app\run_app.bat
echo ============================================
echo.

start "DermaScanAI-FINAL" /MIN "%PY%" -m dermascan.cli web --host 127.0.0.1 --port %PORT%

rem Wait until Final answers (max ~60s)
set /a n=0
:wait
timeout /t 1 /nobreak >nul
set /a n+=1
powershell -NoProfile -Command "try { (Invoke-WebRequest -UseBasicParsing http://127.0.0.1:%PORT%/ -TimeoutSec 2).StatusCode } catch { 0 }" | findstr "200" >nul
if not errorlevel 1 goto open
if !n! geq 60 goto open
goto wait

:open
start "" "http://127.0.0.1:%PORT%/"
echo Browser opened on FINAL. Keep this window open; Ctrl+C does not stop the server.
echo To stop: close the minimized "DermaScanAI-FINAL" window or Task Manager python.
pause
exit /b 0

:final_test
"%PIP%" install -q pytest "numpy^<2.3" "opencv-python-headless>=4.8,^<5" pillow || goto fail
set "DERMASCAN_HOME=%FINAL%"
set "PYTHONPATH=%FINAL%\src"
pushd "%FINAL%"
"%PY%" -m pytest -q
set "RC=%errorlevel%"
popd
exit /b %RC%

:fail
echo Setup failed.
pause
exit /b 1

@echo off
rem DermaScanAI FINAL web (same UI family as Render). Mid PWA: web_app\run_app.bat
rem   run_app.bat       Final ONNX web at http://127.0.0.1:8000
rem   run_app.bat test  Final pytest
setlocal
set "ROOT=%~dp0"
set "FINAL=%ROOT%final_model"
set "VENV=%FINAL%\.export-venv"
set "PY=%VENV%\Scripts\python.exe"
set "PIP=%VENV%\Scripts\pip.exe"

if /i "%~1"=="test" goto final_test

if not exist "%FINAL%\models\encoder.onnx" (
  echo [Final] models\encoder.onnx missing.
  echo Copy from D:\ALL SEMESTERS\DermaScanAI_Release_Files\encoder.onnx
  echo Mid PWA only: web_app\run_app.bat
  pause
  exit /b 1
)

if not exist "%PY%" (
  echo [Final] creating Python 3.12 venv...
  py -3.12 -m venv "%VENV%" || python -m venv "%VENV%" || goto fail
)

echo [Final] ensuring web + onnxruntime deps...
"%PIP%" install -q "fastapi>=0.110" "uvicorn>=0.29" "onnxruntime>=1.17" "numpy<2.3" "opencv-python-headless>=4.8,<5" "pillow>=10" || goto fail

set "DERMASCAN_HOME=%FINAL%"
set "DERMASCAN_ONNX_ONLY=1"
set "PYTHONPATH=%FINAL%\src"

echo.
echo === DermaScanAI FINAL web (not Mid PWA) ===
echo Open: http://127.0.0.1:8000/
echo Mid record UI: web_app\run_app.bat
echo.
start "" "http://127.0.0.1:8000/"
"%PY%" -m dermascan.cli web --host 127.0.0.1 --port 8000
exit /b %errorlevel%

:final_test
if not exist "%PY%" (
  py -3.12 -m venv "%VENV%" || goto fail
)
"%PIP%" install -q pytest "numpy<2.3" "opencv-python-headless>=4.8,<5" pillow || goto fail
set "DERMASCAN_HOME=%FINAL%"
set "PYTHONPATH=%FINAL%\src"
pushd "%FINAL%"
"%PY%" -m pytest -q
set "RC=%errorlevel%"
popd
exit /b %RC%

:fail
echo Setup failed. See messages above.
pause
exit /b 1

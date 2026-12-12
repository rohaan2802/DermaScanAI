@echo off
rem DermaScanAI Final (ONNX ViT). Mid pilot: web_app\run_app.bat
rem   run_app.bat       start Final web and open the browser
rem   run_app.bat test  Final package tests
setlocal
set "FINAL=%~dp0final_model"
if /i "%~1"=="test" goto final_test

set "DERMASCAN_HOME=%FINAL%"
set "PYTHONPATH=%FINAL%\src"
set "PY=%FINAL%\.export-venv\Scripts\python.exe"
if not exist "%PY%" (
  where py >nul 2>nul && (set "PY=py -3.12") || (set "PY=python")
)
if not exist "%FINAL%\models\encoder.onnx" (
  echo Final encoder.onnx missing. Copy from DermaScanAI_Release_Files or run export.
  echo Mid pilot: web_app\run_app.bat
  pause
  exit /b 1
)
start "" "http://127.0.0.1:8000/"
%PY% -m dermascan.cli web --host 127.0.0.1 --port 8000
exit /b %errorlevel%

:final_test
set "DERMASCAN_HOME=%FINAL%"
set "PYTHONPATH=%FINAL%\src"
set "PY=%FINAL%\.export-venv\Scripts\python.exe"
if not exist "%PY%" (
  where py >nul 2>nul && (set "PY=py -3.12") || (set "PY=python")
)
pushd "%FINAL%"
%PY% -m pytest -q
set "RC=%errorlevel%"
popd
exit /b %RC%

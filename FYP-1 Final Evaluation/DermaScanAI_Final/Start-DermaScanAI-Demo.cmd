@echo off
setlocal
cd /d "%~dp0DermaScanAI-model" || exit /b 1
set "PYTHONPATH=%CD%\src;%~dp0.demo-deps"
set "DERMASCAN_HOME=%CD%"
set "DERMASCAN_OFFLINE=1"
set "HF_HOME=%CD%\model_cache"
set "HF_HUB_CACHE=%CD%\model_cache\hub"
set "HF_HUB_OFFLINE=1"
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
if "%~1"=="" goto desktop
py -3.14 -m dermascan.cli %*
exit /b %errorlevel%
:desktop
py -3.14 -m dermascan.cli gui
exit /b %errorlevel%

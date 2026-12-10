@echo off
rem DermaScanAI v0.3.0 (frozen ViT-B/16 + logistic-regression head): desktop app or CLI.
rem   start_gui_demo.cmd                      open the desktop app
rem   start_gui_demo.cmd screen samples\scc_1.jpg --age 70 --region Face
rem Needs: pip install -e ".[ml,gui,web]" and python scripts\fetch_encoder.py (one time, ~330 MB).
setlocal
cd /d "%~dp0.." || exit /b 1
set "PYTHONPATH=%CD%\src;%CD%\.demo-deps"
set "DERMASCAN_HOME=%CD%"
set "DERMASCAN_OFFLINE=1"
set "HF_HOME=%CD%\model_cache"
set "HF_HUB_CACHE=%CD%\model_cache\hub"
set "HF_HUB_OFFLINE=1"
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
set "PY=py -3"
where py >nul 2>nul || set "PY=python"
if "%~1"=="" goto desktop
%PY% -m dermascan.cli %*
exit /b %errorlevel%
:desktop
%PY% -m dermascan.cli gui
exit /b %errorlevel%

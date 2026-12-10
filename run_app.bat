@echo off
rem DermaScanAI web app (Windows).
rem   run_app.bat          start the app and open the browser (first run sets up Python packages)
rem   run_app.bat demo     screen every photo in web_app\demo_images and save web_app\demo_results\demo_screening.csv
rem   run_app.bat test     run the backend tests and the linter
setlocal
set "APP=%~dp0web_app"
if /i "%~1"=="demo" goto demo
if /i "%~1"=="test" goto test
call "%APP%\START_DEMO.bat" %*
exit /b %errorlevel%

:setup
if not exist "%APP%\backend\.venv\Scripts\python.exe" powershell -NoProfile -ExecutionPolicy Bypass -File "%APP%\scripts\setup_local.ps1" || exit /b 1
set "VPY=%APP%\backend\.venv\Scripts\python.exe"
exit /b 0

:demo
call :setup || goto fail
"%VPY%" "%APP%\scripts\fetch_weights.py" || goto fail
pushd "%APP%\backend"
set "DERMA_DB=%TEMP%\dermascanai_demo.db"
"%VPY%" ..\scripts\screen_demo_images.py %2 %3
set "RC=%errorlevel%"
popd
exit /b %RC%

:test
call :setup || goto fail
"%VPY%" -m pip install -q "pytest==8.*" "httpx==0.27.*" "ruff==0.7.*" "pypdf==5.*" || goto fail
pushd "%APP%\backend"
"%VPY%" -m ruff check app tests tools ..\scripts
"%VPY%" -m pytest -q
set "RC=%errorlevel%"
popd
exit /b %RC%

:fail
echo Something failed, see the messages above.
pause
exit /b 1

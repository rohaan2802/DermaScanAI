@echo off
title DermaScanAI local demo
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0app\scripts\start_demo.ps1" %*
if errorlevel 1 pause

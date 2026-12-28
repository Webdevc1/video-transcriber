@echo off
setlocal
title Video Transcriber
if not exist "%~dp0.venv\setup-ok.txt" call "%~dp0setup.bat"
if not exist "%~dp0.venv\setup-ok.txt" goto end
"%~dp0.venv\Scripts\python.exe" "%~dp0transcribe.py" %*
:end
echo.
pause

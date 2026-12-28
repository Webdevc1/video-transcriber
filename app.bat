@echo off
title Video Transcriber
cd /d "%~dp0"

rem Share the Electron that the Alcom desktop mate already downloaded, so there is nothing to download here.
set "SHARED=..\alcom-mate\node_modules\electron\dist\electron.exe"
set "ELECTRON=node_modules\electron\dist\electron.exe"
if not exist "%ELECTRON%" if exist "%SHARED%" set "ELECTRON=%SHARED%"
if exist "%ELECTRON%" goto start

where npm >nul 2>nul || set "PATH=%PATH%;%ProgramFiles%\nodejs"
where npm >nul 2>nul || (
  echo Node.js isn't installed. Get the LTS version from https://nodejs.org and run this again.
  pause
  exit /b 1
)
echo First run without the Alcom desktop mate: downloading what the window needs, one time only...
call npm install
if not exist "%ELECTRON%" call node node_modules\electron\install.js
if not exist "%ELECTRON%" (
  echo Setup failed. Check your internet and run this again.
  pause
  exit /b 1
)

:start
start "" "%ELECTRON%" "%~dp0."

@echo off
setlocal
title Video Transcriber setup
cd /d "%~dp0"
set "LOG=setup_log.txt"
set "UV=.tools\uv.exe"
set "UV_URL=https://github.com/astral-sh/uv/releases/download/0.11.32/uv-x86_64-pc-windows-msvc.zip"
set "UV_SHA=acfde570451cfdb8689fa159a138ee805ba4e241c466432750302c86254b0984"
set "UV_LINK_MODE=copy"
echo === Video Transcriber setup %date% %time% === > "%LOG%"
echo.
echo First-time setup. It downloads several GB, once, so give it a while.
echo It all stays in this folder and doesn't touch your other Python projects.
echo.

echo [1/4] Getting the installer...
if exist "%UV%" goto haveuv
if not exist ".tools" mkdir ".tools"
curl.exe -fL --retry 3 -sS -o ".tools\uv.zip" "%UV_URL%" 2>> "%LOG%"
if errorlevel 1 goto failed
certutil -hashfile ".tools\uv.zip" SHA256 | findstr /i "%UV_SHA%" >nul
if errorlevel 1 (
  echo The installer download is damaged. >> "%LOG%"
  del ".tools\uv.zip"
  goto failed
)
"%SystemRoot%\System32\tar.exe" -xf ".tools\uv.zip" -C ".tools" 2>> "%LOG%"
if not exist "%UV%" goto failed
:haveuv

echo [2/4] Making a private Python 3.11...
if exist ".venv\Scripts\python.exe" goto havevenv
"%UV%" venv --python 3.11 ".venv" 2>> "%LOG%"
if errorlevel 1 goto failed
:havevenv

echo [3/4] Installing PyTorch for your NVIDIA GPU (the big one)...
"%UV%" pip install --python ".venv" "torch==2.8.0+cu128" "torchaudio==2.8.0+cu128" "torchvision==0.23.0+cu128" --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto failed

echo [4/4] Installing WhisperX...
"%UV%" pip install --python ".venv" -r requirements.txt
if errorlevel 1 goto failed

".venv\Scripts\python.exe" -c "import torch, whisperx; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT FOUND, will be slow')" 2>> "%LOG%"
if errorlevel 1 goto failed
echo ok > ".venv\setup-ok.txt"
echo.
echo Setup finished.
exit /b 0

:failed
echo.
echo Setup stopped. Check your internet and run it again; it carries on from where it was.
echo If it stops again, copy what this window says to Claude.
exit /b 1

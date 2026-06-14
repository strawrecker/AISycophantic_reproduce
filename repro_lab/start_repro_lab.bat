@echo off
setlocal

set PORT=%1
if "%PORT%"=="" set PORT=8765

set REPRO_LAB_PORT=%PORT%
set REPRO_LAB_HOST=127.0.0.1

cd /d "%~dp0"

echo Starting Sycophancy Reproduction Lab...
echo URL: http://127.0.0.1:%PORT%
echo Press Ctrl+C in this window to stop the server.

python server.py

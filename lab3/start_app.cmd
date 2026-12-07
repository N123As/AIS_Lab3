@echo off
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "HF_HOME=%~dp0..\lab2\.cache\huggingface"
set "TEMP=%~dp0..\lab2\.tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
set "LAB_PYTHON=%~dp0..\lab2\.venv\Scripts\python.exe"
if not exist "%LAB_PYTHON%" set "LAB_PYTHON=python"
"%LAB_PYTHON%" sentiment_app.py
pause

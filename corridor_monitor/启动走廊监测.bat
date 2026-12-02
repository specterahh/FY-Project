@echo off
cd /d "%~dp0"
set PYW=%~dp0..\crowd_panic\.venv\Scripts\pythonw.exe
if exist "%PYW%" (
  start "" "%PYW%" "%~dp0app.py"
) else (
  echo Cannot find pythonw: %PYW%
  pause
)

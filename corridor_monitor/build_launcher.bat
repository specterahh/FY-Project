@echo off
setlocal
cd /d "%~dp0"
set PY=%~dp0..\crowd_panic\.venv\Scripts\python.exe
"%PY%" -m PyInstaller --noconfirm --noconsole --onefile --name CorridorMonitor --distpath . --workpath _build --specpath _build launcher.py
if exist _build rmdir /s /q _build
echo Built CorridorMonitor.exe
endlocal

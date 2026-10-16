@echo off
rem Run Octane from source (needs the .venv created by build.ps1 / README steps).
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Create the environment first:  python -m venv .venv ^&^& .venv\Scripts\python -m pip install -r requirements.txt
  pause & exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" app.py %*

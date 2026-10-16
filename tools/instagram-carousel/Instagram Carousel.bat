@echo off
rem Make an Instagram carousel from photos, then open instagram.com. Run it, or drop photos/folders on this file.
rem Uses Octane's .venv (see README.md, Run - From source).
set "OCTANE=%~dp0..\.."
if not exist "%OCTANE%\.venv\Scripts\pythonw.exe" (
  echo Create Octane's environment first:  python -m venv .venv ^&^& .venv\Scripts\python -m pip install -r requirements.txt
  pause & exit /b 1
)
start "" "%OCTANE%\.venv\Scripts\pythonw.exe" "%~dp0instagram_carousel.py" %*

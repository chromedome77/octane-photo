@echo off
rem Upload photos to iCloud Photos through Apple's own app or website. Run it, or drop photos/folders on this file.
rem Uses Octane's .venv (see README.md, Run - From source).
set "OCTANE=%~dp0..\.."
if not exist "%OCTANE%\.venv\Scripts\pythonw.exe" (
  echo Create Octane's environment first:  python -m venv .venv ^&^& .venv\Scripts\python -m pip install -r requirements.txt
  pause & exit /b 1
)
start "" "%OCTANE%\.venv\Scripts\pythonw.exe" "%~dp0icloud_upload.py" %*

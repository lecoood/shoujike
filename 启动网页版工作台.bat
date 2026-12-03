@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing local Python environment. Run setup.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" web_server.py
if errorlevel 1 pause

@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    "%LocalAppData%\Programs\Python\Python312\python.exe" -m venv .venv
  ) else (
    py -3.12 -m venv .venv
    if errorlevel 1 python -m venv .venv
  )
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt -r requirements-web.txt
if errorlevel 1 pause

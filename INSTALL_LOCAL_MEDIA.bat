@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run RUN.bat first so the virtual environment exists.
  exit /b 1
)
".venv\Scripts\python.exe" -m waerhouse.localgen.install
exit /b %ERRORLEVEL%

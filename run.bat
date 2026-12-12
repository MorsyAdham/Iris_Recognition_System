@echo off
rem Start the iris recognition app and open it in the browser. Close this window to stop it.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo No .venv found. Set it up first:
    echo     py -m venv .venv
    echo     .venv\Scripts\python -m pip install -r requirements.txt
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m iris.app %*
if errorlevel 1 pause

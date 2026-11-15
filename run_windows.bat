@echo off
rem IEM Measure launcher for Windows: creates .venv on first run, then starts the app.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [IEM Measure] Creating virtual environment...
    py -3 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo Python 3.10 or later is required: https://www.python.org/downloads/
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install packages.
        pause
        exit /b 1
    )
)
start "" ".venv\Scripts\pythonw.exe" -m iem_measure %*

@echo off
rem Builds a standalone folder dist\IEM_Measure\IEM_Measure.exe with PyInstaller.
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv 2>nul || python -m venv .venv
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt pyinstaller
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --windowed --name IEM_Measure ^
    --collect-all _sounddevice_data ^
    --exclude-module tkinter --exclude-module matplotlib ^
    run.py
if errorlevel 1 (
    echo Build failed.
    pause
    exit /b 1
)
echo.
echo Done: dist\IEM_Measure\IEM_Measure.exe
pause

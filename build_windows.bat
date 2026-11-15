@echo off
rem Builds the Windows distribution (see packaging\windows\build.py):
rem   dist\IEM_Measure\IEM_Measure.exe, portable zip, and Setup.exe (if Inno Setup 6 is installed).
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo Python 3.10 or later is required: https://www.python.org/downloads/
        goto :fail
    )
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements.txt pyinstaller
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" packaging\windows\build.py %*
if errorlevel 1 goto :fail
echo.
echo Done. See the dist folder.
popd
pause
exit /b 0
:fail
echo Build failed.
popd
pause
exit /b 1

@echo off
REM ====================================================================
REM  One-click pipeline launcher.  Double-click this file in Explorer.
REM  It activates the .venv and runs the whole pipeline (run_all.py).
REM
REM  To pass options, run from a terminal instead, e.g.:
REM      run_all.bat --limit 200
REM      run_all.bat --from embed
REM ====================================================================
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo .venv not found. Run setup first:
    echo     powershell -ExecutionPolicy Bypass -File .\setup.ps1
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python run_all.py %*

echo.
echo ===== Finished. Press any key to close this window. =====
pause >nul

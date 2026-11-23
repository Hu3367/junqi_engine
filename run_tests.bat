@echo off
REM ============================================================
REM Junqi Engine Test Runner (Pure ASCII + CRLF for cmd.exe)
REM ============================================================
setlocal
cd /d "%~dp0."

set "PY="
if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"
if not defined PY if exist "..\venv_junqi_engine\Scripts\python.exe" set "PY=..\venv_junqi_engine\Scripts\python.exe"

echo ========================================
echo Junqi Engine Test Suite
echo ========================================
echo.

if defined PY (
    echo Using interpreter: %PY%
    echo Running tests...
    echo.
    "%PY%" -m pytest tests/ -v --tb=short
) else (
    echo WARNING: virtual environment not found.
    echo   looked for: venv\Scripts\python.exe
    echo   looked for: ..\venv_junqi_engine\Scripts\python.exe
    echo.
    echo Falling back to python on PATH...
    echo.
    python -m pytest tests/ -v --tb=short
)

echo.
echo ========================================
echo Tests completed!
echo ========================================
endlocal
pause

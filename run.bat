@echo off
REM ============================================================
REM Junqi Engine Unified Launcher (Pure ASCII + CRLF for cmd.exe)
REM   run.bat gui
REM   run.bat calc
REM   run.bat benchmark --model models/best.pt
REM   run.bat train_rl --epochs 5 --games 64 --sims 200
REM   run.bat gate --a p4hybrid --b expert2 --seeds 50
REM   run.bat test
REM ============================================================
setlocal
cd /d "%~dp0."

set "PY="
if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"
if not defined PY if exist "..\venv_junqi_engine\Scripts\python.exe" set "PY=..\venv_junqi_engine\Scripts\python.exe"

if not defined PY (
    echo [ERROR] Virtual environment not found. Checked:
    echo     venv\Scripts\python.exe
    echo     ..\venv_junqi_engine\Scripts\python.exe
    exit /b 1
)

if /i "%~1"=="test" (
    "%PY%" -m pytest tests/ -v --tb=short
    endlocal
    exit /b %ERRORLEVEL%
)

if "%~1"=="" (
    echo Usage: run.bat ^<subcommand^> [args...]
    echo.
    "%PY%" -m junqi --help
    endlocal
    exit /b 0
)

"%PY%" -m junqi %*
set "RC=%ERRORLEVEL%"
endlocal & exit /b %RC%

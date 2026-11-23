@echo off
REM ============================================================
REM Activate Junqi Engine Virtual Environment (cmd.exe)
REM ============================================================
setlocal
cd /d "%~dp0."

set "ACT="
if exist "venv\Scripts\activate.bat" set "ACT=venv\Scripts\activate.bat"
if not defined ACT if exist "..\venv_junqi_engine\Scripts\activate.bat" set "ACT=..\venv_junqi_engine\Scripts\activate.bat"

if not defined ACT (
    echo [ERROR] Virtual environment not found. Checked:
    echo     venv\Scripts\activate.bat
    echo     ..\venv_junqi_engine\Scripts\activate.bat
    endlocal
    exit /b 1
)

if defined VIRTUAL_ENV (
    if not exist "%VIRTUAL_ENV%\Scripts\python.exe" (
        echo [!] Clearing stale VIRTUAL_ENV: %VIRTUAL_ENV%
        set "VIRTUAL_ENV="
    )
)

echo Activating virtualenv: %ACT%
endlocal & call "%ACT%" & cmd /k

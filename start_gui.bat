@echo off
REM ============================================================
REM Junqi Engine GUI Launcher (Pure ASCII + CRLF for cmd.exe)
REM Note: Keep pure 7-bit ASCII and CRLF so cmd.exe never corrupts
REM byte offsets when project path contains spaces or CJK chars.
REM ============================================================
setlocal
cd /d "%~dp0."

set "PY="
if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"
if not defined PY if exist "..\venv_junqi_engine\Scripts\python.exe" set "PY=..\venv_junqi_engine\Scripts\python.exe"

if not defined PY (
    echo [ERROR] Project virtualenv not found: ..\venv_junqi_engine\Scripts\python.exe
    pause
    endlocal
    exit /b 1
)

"%PY%" main.py gui %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [ERROR] GUI exited with code %RC%.
    pause
)
endlocal & exit /b %RC%

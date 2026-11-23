@echo off
setlocal
cd /d "%~dp0"

set "PY="
if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"
if not defined PY if exist "..\venv_junqi_engine\Scripts\python.exe" set "PY=..\venv_junqi_engine\Scripts\python.exe"

if not defined PY (
    echo ERROR: 未找到项目虚拟环境 ..\venv_junqi_engine\Scripts\python.exe
    pause
    exit /b 1
)

"%PY%" main.py gui %*
endlocal

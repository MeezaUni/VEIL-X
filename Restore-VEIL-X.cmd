@echo off
setlocal
set "PSModulePath="
cd /d "%~dp0" || exit /b 1
set "VEILX_DATA_ROOT=%CD%\veilx_data"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "scripts\restore-runtime.ps1"
if errorlevel 1 (
    echo See README.md for private access or the manual setup.
    if "%~1"=="" pause
    exit /b 1
)
if /i "%~1"=="models" exit /b 0
call run_veilx.bat --no-examples
exit /b %errorlevel%

@echo off
setlocal EnableExtensions

for %%I in ("%~dp0..") do set "REPO=%%~fI"
for %%I in ("%REPO%\..") do set "WORKSPACE=%%~fI"
set "STARTER=%REPO%\tools\start_lab_web_server.ps1"
set "PORT=8000"

cd /d "%REPO%"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%STARTER%" -BindHost 0.0.0.0 -Port %PORT%

echo.
echo Server stopped.
pause

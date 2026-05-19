@echo off
setlocal EnableExtensions

for %%I in ("%~dp0..") do set "REPO=%%~fI"
for %%I in ("%REPO%\..") do set "WORKSPACE=%%~fI"
set "STARTER=%REPO%\tools\start_lab_web_cloudflare.ps1"
set "PORT=8000"

cd /d "%REPO%"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%STARTER%" -Port %PORT%

echo.
echo Cloudflare tunnel stopped.
pause

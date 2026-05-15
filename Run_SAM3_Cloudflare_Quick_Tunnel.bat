@echo off
setlocal EnableExtensions

set "WORKSPACE=D:\work_autel\segmentation"
set "REPO=%WORKSPACE%\CVPRW26-MeViSv2TrackSolution"
set "STARTER=%REPO%\tools\start_lab_web_cloudflare.ps1"
set "PORT=8000"

cd /d "%REPO%"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%STARTER%" -Port %PORT%

echo.
echo Cloudflare tunnel stopped.
pause

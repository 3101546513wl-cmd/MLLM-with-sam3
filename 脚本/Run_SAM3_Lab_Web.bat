@echo off
setlocal EnableExtensions

set "WORKSPACE=D:\work_autel\segmentation"
set "REPO=%WORKSPACE%\CVPRW26-MeViSv2TrackSolution"
set "STARTER=%REPO%\tools\start_lab_web_server.ps1"
set "PORT=8000"

cd /d "%REPO%"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%STARTER%" -BindHost 0.0.0.0 -Port %PORT%

echo.
echo Server stopped.
pause

@echo off
setlocal EnableExtensions
set "WORKSPACE=D:\work_autel\segmentation"
set "REPO=%WORKSPACE%\CVPRW26-MeViSv2TrackSolution"
set "LAUNCHER=%REPO%\tools\sam3_experiment_launcher.ps1"
set "PYTHON=%WORKSPACE%\envs\sam3\python.exe"
set "POWERSHELL=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"

echo ============================================================
echo  SAM3 Experiment Launcher
echo ============================================================
echo Workspace: %WORKSPACE%
echo Repo     : %REPO%
echo.

if not exist "%POWERSHELL%" (
  echo ERROR: powershell.exe not found.
  echo Path: %POWERSHELL%
  echo.
  pause
  exit /b 1
)

if not exist "%REPO%" (
  echo ERROR: repo directory not found.
  echo Path: %REPO%
  echo.
  pause
  exit /b 1
)

if not exist "%LAUNCHER%" (
  echo ERROR: launcher script not found.
  echo Path: %LAUNCHER%
  echo.
  pause
  exit /b 1
)

if not exist "%PYTHON%" (
  echo ERROR: python env not found.
  echo Path: %PYTHON%
  echo.
  pause
  exit /b 1
)

cd /d "%REPO%"
echo Starting PowerShell menu...
echo.
"%POWERSHELL%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%LAUNCHER%" %*
set "EXITCODE=%ERRORLEVEL%"
echo.
echo Launcher exited with code %EXITCODE%.
echo.
pause
exit /b %EXITCODE%

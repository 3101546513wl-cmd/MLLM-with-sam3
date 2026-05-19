@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO=%%~fI"
for %%I in ("%REPO%\..") do set "WORKSPACE=%%~fI"
set "PYTHON=%WORKSPACE%\envs\sam3\python.exe"
if exist "%REPO%\sam3_mask_refinement_2026-05-18" (
  set "DEFAULT_HANDOFF=%REPO%\sam3_mask_refinement_2026-05-18"
) else (
  set "DEFAULT_HANDOFF=%WORKSPACE%\sam3_mask_refinement_2026-05-18"
)
set "DEFAULT_OUTPUT_ROOT=%REPO%\output\refine"
set "HANDOFF=%DEFAULT_HANDOFF%"
set "OUTPUT_ROOT=%DEFAULT_OUTPUT_ROOT%"
set "TOOL=%REPO%\tools\sam3_refine_handoff.py"
set "SAM3_ROOT=%REPO%\sam3_official"
set "CHECKPOINT=%REPO%\checkpoints\sam3.pt"

echo ============================================================
echo SAM3 handoff refinement runner
echo ============================================================
echo Workspace : %WORKSPACE%
echo Repo      : %REPO%
echo Python    : %PYTHON%
echo Default handoff : %DEFAULT_HANDOFF%
echo Default output  : %DEFAULT_OUTPUT_ROOT%
echo.

if not exist "%PYTHON%" (
  echo Default Python env not found: %PYTHON%
  set /p "PYTHON_IN=Python.exe path: "
  if not "%PYTHON_IN%"=="" set "PYTHON=%PYTHON_IN:"=%"
  if not exist "%PYTHON%" (
    echo ERROR: Python env not found: %PYTHON%
    pause
    exit /b 1
  )
)
if not exist "%TOOL%" (
  echo ERROR: tool not found: %TOOL%
  pause
  exit /b 1
)

set /p "HANDOFF_IN=Handoff package path [default: %DEFAULT_HANDOFF%]: "
if not "%HANDOFF_IN%"=="" set "HANDOFF=%HANDOFF_IN:"=%"
if not exist "%HANDOFF%" (
  echo ERROR: handoff package not found: %HANDOFF%
  pause
  exit /b 1
)

set /p "OUTPUT_IN=Output root [default: %DEFAULT_OUTPUT_ROOT%]: "
if not "%OUTPUT_IN%"=="" set "OUTPUT_ROOT=%OUTPUT_IN:"=%"

set "PRIORITY=P0"
set /p "PRIORITY_IN=Priority [P0/P1/P2/all, default P0]: "
if not "%PRIORITY_IN%"=="" set "PRIORITY=%PRIORITY_IN%"
if /I not "%PRIORITY%"=="P0" if /I not "%PRIORITY%"=="P1" if /I not "%PRIORITY%"=="P2" if /I not "%PRIORITY%"=="all" (
  echo ERROR: invalid priority: %PRIORITY%
  pause
  exit /b 1
)

set "OVERWRITE_ARG=--overwrite"
set /p "OW=Overwrite existing output? [Y/n]: "
if /I "%OW%"=="n" set "OVERWRITE_ARG="

set "REVIEW_ARG="
set /p "RV=Enable post LLM review? [Y/n]: "
if /I "%RV%"=="n" set "REVIEW_ARG=--no-llm-review"

set "COMBINE_ARG=--combine"
set /p "CB=Generate colored combine overlays? [Y/n]: "
if /I "%CB%"=="n" set "COMBINE_ARG="

if /I not "%PRIORITY%"=="P2" (
  if not exist "%SAM3_ROOT%" (
    echo ERROR: SAM3 official root not found: %SAM3_ROOT%
    pause
    exit /b 1
  )
  if not exist "%CHECKPOINT%" (
    echo Default SAM3 checkpoint not found: %CHECKPOINT%
    set /p "CHECKPOINT_IN=SAM3 checkpoint path: "
    if not "%CHECKPOINT_IN%"=="" set "CHECKPOINT=%CHECKPOINT_IN:"=%"
    if not exist "%CHECKPOINT%" (
      echo ERROR: SAM3 checkpoint not found: %CHECKPOINT%
      pause
      exit /b 1
    )
  )
  call :EnsureApiKey
  if errorlevel 1 (
    pause
    exit /b 1
  )
)

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"

echo.
echo Running:
echo   "%PYTHON%" "%TOOL%" --handoff-root "%HANDOFF%" --output-root "%OUTPUT_ROOT%" --sam3-official-root "%SAM3_ROOT%" --checkpoint "%CHECKPOINT%" --priority "%PRIORITY%" %OVERWRITE_ARG% %REVIEW_ARG% %COMBINE_ARG%
echo.

"%PYTHON%" "%TOOL%" --handoff-root "%HANDOFF%" --output-root "%OUTPUT_ROOT%" --sam3-official-root "%SAM3_ROOT%" --checkpoint "%CHECKPOINT%" --priority "%PRIORITY%" %OVERWRITE_ARG% %REVIEW_ARG% %COMBINE_ARG%
set "EXIT_CODE=%ERRORLEVEL%"
echo.
if "%EXIT_CODE%"=="0" (
  echo Done.
) else (
  echo Failed with exit code %EXIT_CODE%.
)
pause
exit /b %EXIT_CODE%

:EnsureApiKey
if defined QWEN_API_KEY exit /b 0
if defined DASHSCOPE_API_KEY exit /b 0
if defined OPENAI_API_KEY exit /b 0
if defined ARK_API_KEY exit /b 0
if defined SAM3_AGENT_API_KEY exit /b 0

echo API key was not found in environment. The next prompt is masked and will not echo the key.
set "APIKEY="
for /f "usebackq delims=" %%A in (`powershell -NoProfile -ExecutionPolicy Bypass -Command "$sec = Read-Host 'Enter API key for Qwen/OpenAI-compatible endpoint' -AsSecureString; $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec); try { [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr) } finally { if ($ptr -ne [IntPtr]::Zero) { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) } }"`) do set "APIKEY=%%A"
if not defined APIKEY (
  echo ERROR: API key is required for P0/P1 refinement.
  exit /b 1
)
set "QWEN_API_KEY=%APIKEY%"
set "APIKEY="
exit /b 0

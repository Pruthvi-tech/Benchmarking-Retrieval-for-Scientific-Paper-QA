@echo off
setlocal EnableExtensions

rem Resolve project root relative to this batch file (supports spaces in path)
set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"

set "VENV_PYTHON=%PROJECT_ROOT%\.venv\Scripts\python.exe"
set "LAUNCHER_SCRIPT=%PROJECT_ROOT%\scripts\project_launcher.py"

echo ============================================================
echo   ResearchQA - Safe Shutdown
echo ============================================================
echo Project Root: "%PROJECT_ROOT%"

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Python virtual environment not found at "%VENV_PYTHON%".
    if not defined RESEARCHQA_NO_PAUSE pause
    exit /b 1
)

"%VENV_PYTHON%" "%LAUNCHER_SCRIPT%" stop --root "%PROJECT_ROOT%"
set "EXIT_CODE=%ERRORLEVEL%"

echo.
echo Shutdown check complete. Database, experiments, and logs remain intact.
if not "%EXIT_CODE%"=="0" (
    if not defined RESEARCHQA_NO_PAUSE pause
)
exit /b %EXIT_CODE%

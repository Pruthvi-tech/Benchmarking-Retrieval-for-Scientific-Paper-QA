@echo off
setlocal EnableExtensions

rem Resolve project root relative to this batch file (supports spaces in path)
set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"

set "VENV_PYTHON=%PROJECT_ROOT%\.venv\Scripts\python.exe"
set "LAUNCHER_SCRIPT=%PROJECT_ROOT%\scripts\project_launcher.py"

echo ============================================================
echo   ResearchQA - Scientific Retrieval Benchmarking Launcher
echo ============================================================
echo Project Root: "%PROJECT_ROOT%"

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Python virtual environment not found at:
    echo         "%VENV_PYTHON%"
    echo Please create .venv and install backend\requirements.txt first.
    if not defined RESEARCHQA_NO_PAUSE pause
    exit /b 1
)

if not exist "%LAUNCHER_SCRIPT%" (
    echo [ERROR] Launcher helper not found at:
    echo         "%LAUNCHER_SCRIPT%"
    if not defined RESEARCHQA_NO_PAUSE pause
    exit /b 1
)

set "NODE_HINT="
for /f "delims=" %%I in ('where node 2^>nul') do (
    if not defined NODE_HINT set "NODE_HINT=%%I"
)
if not defined NODE_HINT (
    if exist "%ProgramFiles%\nodejs\node.exe" set "NODE_HINT=%ProgramFiles%\nodejs\node.exe"
)
if not defined NODE_HINT (
    if exist "%ProgramFiles(x86)%\nodejs\node.exe" set "NODE_HINT=%ProgramFiles(x86)%\nodejs\node.exe"
)
if not defined NODE_HINT (
    if exist "%LocalAppData%\Programs\nodejs\node.exe" set "NODE_HINT=%LocalAppData%\Programs\nodejs\node.exe"
)

if defined NODE_HINT (
    "%VENV_PYTHON%" "%LAUNCHER_SCRIPT%" start --root "%PROJECT_ROOT%" --node-exe "%NODE_HINT%" %*
) else (
    "%VENV_PYTHON%" "%LAUNCHER_SCRIPT%" start --root "%PROJECT_ROOT%" %*
)
set "EXIT_CODE=%ERRORLEVEL%"

if "%EXIT_CODE%"=="0" (
    echo.
    echo [READY] ResearchQA is running:
    echo         Frontend : http://127.0.0.1:5173
    echo         Backend  : http://127.0.0.1:8000
    echo         API Docs : http://127.0.0.1:8000/docs
    echo         Use Stop_Project.bat to shut down servers cleanly.
) else (
    echo.
    echo [FAILED] Startup encountered an error, exit code %EXIT_CODE%.
    if not defined RESEARCHQA_NO_PAUSE pause
)

exit /b %EXIT_CODE%

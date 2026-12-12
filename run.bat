@echo off
setlocal
cd /d "%~dp0"
title NEXUS - Shipping Decision Intelligence

echo ========================================
echo   NEXUS - Starting the application
echo ========================================

where py >nul 2>nul
if %errorlevel%==0 (
    set "PYTHON=py -3"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set "PYTHON=python"
    ) else (
        echo ERROR: Python was not found.
        echo Install Python 3.11, 3.12, or 3.13 from https://www.python.org/downloads/
        echo During installation, enable "Add Python to PATH".
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating the project's virtual environment...
    %PYTHON% -m venv .venv
    if errorlevel 1 goto :error
) else (
    echo [1/3] Virtual environment already exists.
)

echo [2/3] Installing/checking required packages...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :error
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :error

echo [3/3] Launching NEXUS in your browser...
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Something went wrong while setting up or launching NEXUS.
echo Check the error above. Ensure you have internet access for package installation.
pause
exit /b 1

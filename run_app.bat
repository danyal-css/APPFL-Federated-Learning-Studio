@echo off
REM ==========================================================================
REM  APPFL Federated Learning Studio - Windows launcher
REM  https://github.com/danyal-css/APPFL-Federated-Learning-Studio
REM ==========================================================================
setlocal EnableExtensions
title APPFL Federated Learning Studio

REM 1) Go to the folder that contains this file (the project root)
cd /d "%~dp0"
echo.
echo  ============================================================
echo    APPFL Federated Learning Studio
echo  ============================================================
echo   Project folder : %CD%

REM 2) Find and activate the existing virtual environment
REM    a) appfl_env inside this project folder
REM    b) the original location C:\Users\Hp\Downloads\APPFL-main\appfl_env
REM    c) APPFL_VENV environment variable (set APPFL_VENV=path\to\venv)
set "VENV_DIR="
if defined APPFL_VENV if exist "%APPFL_VENV%\Scripts\activate.bat" set "VENV_DIR=%APPFL_VENV%"
if not defined VENV_DIR if exist "%~dp0appfl_env\Scripts\activate.bat" set "VENV_DIR=%~dp0appfl_env"
if not defined VENV_DIR if exist "C:\Users\Hp\Downloads\APPFL-main\appfl_env\Scripts\activate.bat" set "VENV_DIR=C:\Users\Hp\Downloads\APPFL-main\appfl_env"

if not defined VENV_DIR (
    echo.
    echo  [ERROR] Virtual environment "appfl_env" was not found.
    echo          Looked in:
    echo            %~dp0appfl_env
    echo            C:\Users\Hp\Downloads\APPFL-main\appfl_env
    echo          Set APPFL_VENV to your environment folder, e.g.
    echo            set APPFL_VENV=C:\path\to\appfl_env
    echo          and run this file again.
    goto :fail
)
echo   Virtual env    : %VENV_DIR%
call "%VENV_DIR%\Scripts\activate.bat"
if errorlevel 1 (
    echo  [ERROR] Could not activate "%VENV_DIR%".
    goto :fail
)

REM 3) Check required packages
python --version >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Python is not available in the virtual environment.
    goto :fail
)
python -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo.
    echo  [ERROR] Streamlit is not installed in this environment.
    echo          Install the GUI dependencies with:
    echo            pip install -r requirements-gui.txt
    goto :fail
)
python -c "import plotly, pandas, reportlab, psutil" >nul 2>&1
if errorlevel 1 (
    echo.
    echo  [ERROR] Some GUI dependencies are missing - plotly, pandas, reportlab or psutil.
    echo          Install them with:
    echo            pip install -r requirements-gui.txt
    goto :fail
)
python -c "import appfl, torch, torchvision" >nul 2>&1
if errorlevel 1 (
    echo.
    echo  [ERROR] APPFL, PyTorch or torchvision cannot be imported.
    echo          Check your APPFL installation, e.g.:
    echo            python -c "import appfl, torch, torchvision"
    goto :fail
)
for /f "delims=" %%v in ('python -c "import torch; print(torch.__version__)"') do set "TORCH_VER=%%v"
echo   PyTorch        : %TORCH_VER%

REM 3b) MPI check - only needed for "MPI Distributed Training" mode (warning only)
set "MPIEXEC_EXE="
if defined MSMPI_BIN if exist "%MSMPI_BIN%mpiexec.exe" set "MPIEXEC_EXE=%MSMPI_BIN%mpiexec.exe"
if not defined MPIEXEC_EXE for /f "delims=" %%m in ('where mpiexec 2^>nul') do if not defined MPIEXEC_EXE set "MPIEXEC_EXE=%%m"
python -c "from mpi4py import MPI" >nul 2>&1
if errorlevel 1 (
    echo   MPI            : WARNING - mpi4py cannot be imported; MPI mode will be unavailable
) else if not defined MPIEXEC_EXE (
    echo   MPI            : WARNING - mpiexec.exe not found; install Microsoft MPI for MPI mode
) else (
    echo   MPI            : %MPIEXEC_EXE%
)
echo.

REM 4) Launch the GUI
echo  Starting the application ...
echo.
echo     Open your browser at:  http://localhost:8501
echo.
echo  Keep this window open while you use the Studio. Press Ctrl+C to stop.
echo.
python -m streamlit run app.py --server.port 8501
if errorlevel 1 (
    echo.
    echo  [ERROR] Streamlit exited with an error. If port 8501 is busy, close the
    echo          other application or run:  python -m streamlit run app.py --server.port 8502
    goto :fail
)
endlocal
exit /b 0

:fail
echo.
pause
endlocal
exit /b 1

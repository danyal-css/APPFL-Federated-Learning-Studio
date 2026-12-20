@echo off
REM ==========================================================================
REM  APPFL Federated Learning Studio - Federated Learning via MPI (no GUI)
REM
REM  Usage:   run_mpi_experiment.bat [clients] [rounds] [local_steps]
REM  Default: run_mpi_experiment.bat 3 2 100
REM           -> mpiexec -n 4 : rank 0 = FL server, ranks 1..3 = FL clients
REM  Check:   run_mpi_experiment.bat check   (MPI hello test only)
REM
REM  Results appear in outputs\ and in the GUI (Results & Reports).
REM ==========================================================================
setlocal EnableExtensions
title Federated Learning via MPI
cd /d "%~dp0"

set "VENV_DIR="
if defined APPFL_VENV if exist "%APPFL_VENV%\Scripts\activate.bat" set "VENV_DIR=%APPFL_VENV%"
if not defined VENV_DIR if exist "%~dp0appfl_env\Scripts\activate.bat" set "VENV_DIR=%~dp0appfl_env"
if not defined VENV_DIR if exist "C:\Users\Hp\Downloads\APPFL-main\appfl_env\Scripts\activate.bat" set "VENV_DIR=C:\Users\Hp\Downloads\APPFL-main\appfl_env"
if not defined VENV_DIR (
    echo [ERROR] Virtual environment appfl_env not found. Set APPFL_VENV and retry.
    goto :fail
)
call "%VENV_DIR%\Scripts\activate.bat"

REM Locate Microsoft MPI mpiexec.exe
set "MPIEXEC_EXE="
if defined APPFL_MPIEXEC if exist "%APPFL_MPIEXEC%" set "MPIEXEC_EXE=%APPFL_MPIEXEC%"
if not defined MPIEXEC_EXE if defined MSMPI_BIN if exist "%MSMPI_BIN%mpiexec.exe" set "MPIEXEC_EXE=%MSMPI_BIN%mpiexec.exe"
if not defined MPIEXEC_EXE if exist "C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" set "MPIEXEC_EXE=C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
if not defined MPIEXEC_EXE for /f "delims=" %%m in ('where mpiexec 2^>nul') do if not defined MPIEXEC_EXE set "MPIEXEC_EXE=%%m"
if not defined MPIEXEC_EXE (
    echo [ERROR] mpiexec.exe not found. Install Microsoft MPI or set APPFL_MPIEXEC.
    goto :fail
)
python -c "from mpi4py import MPI; print('mpi4py OK -', MPI.Get_library_version().splitlines()[0])"
if errorlevel 1 (
    echo [ERROR] mpi4py cannot be imported in this environment.
    goto :fail
)
echo mpiexec: %MPIEXEC_EXE%

if /i "%~1"=="check" (
    echo Running MPI hello test with 4 processes ...
    "%MPIEXEC_EXE%" -n 4 python -m mpi4py.bench helloworld
    goto :end
)

set "CLIENTS=%~1"
if "%CLIENTS%"=="" set "CLIENTS=3"
set "ROUNDS=%~2"
if "%ROUNDS%"=="" set "ROUNDS=2"
set "STEPS=%~3"
if "%STEPS%"=="" set "STEPS=100"
set /a NPROC=%CLIENTS%+1
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "WANDB_MODE=disabled"

echo.
echo Federated Learning via MPI: 1 server + %CLIENTS% clients = %NPROC% MPI processes, %ROUNDS% rounds
echo   "%MPIEXEC_EXE%" -n %NPROC% python backend\mpi_runner.py --rounds %ROUNDS% --local-steps %STEPS%
echo.
"%MPIEXEC_EXE%" -n %NPROC% python backend\mpi_runner.py --rounds %ROUNDS% --local-steps %STEPS%
if errorlevel 1 (
    echo [ERROR] MPI run failed - see the messages above.
    goto :fail
)
echo.
echo Done. Open the GUI (run_app.bat) - Results ^& Reports - to view and export the experiment.
:end
endlocal
pause
exit /b 0

:fail
pause
endlocal
exit /b 1

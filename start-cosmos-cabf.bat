@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem Keep this launcher in the checkout. A desktop shortcut can point to it.
set "TOOLBOX=%~dp0."

rem For a custom Conda installation, set COSMOS_CONDA_BAT to its condabin\conda.bat.
set "CONDA_BAT=%COSMOS_CONDA_BAT%"

if not exist "%TOOLBOX%\cosmos_toolbox\__main__.py" (
    echo Toolbox not found. Keep this BAT in the Cosmos toolbox folder.
    echo Checked "%TOOLBOX%"
    goto :failed
)
if not defined CONDA_BAT if defined CONDA_EXE (
    for %%F in ("%CONDA_EXE%") do if exist "%%~dpF..\condabin\conda.bat" set "CONDA_BAT=%%~dpF..\condabin\conda.bat"
)
rem Prefer a standard installation that already contains cabf.
set "FALLBACK="
for %%D in (
    "%USERPROFILE%\miniconda3"
    "%LOCALAPPDATA%\miniconda3"
    "%USERPROFILE%\anaconda3"
    "%LOCALAPPDATA%\anaconda3"
    "%ProgramData%\miniconda3"
    "%ProgramData%\anaconda3"
) do if exist "%%~D\condabin\conda.bat" (
    if not defined FALLBACK set "FALLBACK=%%~D\condabin\conda.bat"
    if not defined CONDA_BAT if exist "%%~D\envs\cabf\python.exe" set "CONDA_BAT=%%~D\condabin\conda.bat"
)
if not defined CONDA_BAT for %%F in (conda.bat) do set "CONDA_BAT=%%~$PATH:F"
if not defined CONDA_BAT set "CONDA_BAT=%FALLBACK%"
if not exist "%CONDA_BAT%" (
    echo Conda not found. Run conda info --base in Anaconda Prompt.
    echo Set COSMOS_CONDA_BAT to the base path followed by \condabin\conda.bat
    goto :failed
)
call "%CONDA_BAT%" activate cabf
if errorlevel 1 (
    echo Could not activate cabf. Check conda env list.
    goto :failed
)
if not exist "%CONDA_PREFIX%\python.exe" (
    echo Python not found in the cabf environment.
    goto :failed
)

pushd "%TOOLBOX%" || goto :failed
set "COSMOS_TOOLBOX_ROOT=%CD%"
for %%D in ("..\..") do set "COSMOS_ROOT=%%~fD"
set "PYTHONPATH=%CD%;%CD%\modules;%CD%\shared\cabf_common;%COSMOS_ROOT%;%PYTHONPATH%"
"%CONDA_PREFIX%\python.exe" -m cosmos_toolbox %*
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" goto :failed
exit /b 0

:failed
pause
exit /b 1

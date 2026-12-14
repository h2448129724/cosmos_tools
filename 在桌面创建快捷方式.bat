@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem This BAT and the script under scripts share a name to avoid code-page issues.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\%~n0.ps1" -Cabf
if errorlevel 1 (
    pause
    exit /b 1
)
exit /b 0

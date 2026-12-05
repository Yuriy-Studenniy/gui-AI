@echo off
setlocal
set "ROOT=%~dp0..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "EDITOR=%~dp0prompt_editor.py"
cd /d "%ROOT%"
where py >nul 2>nul
if not errorlevel 1 (py -3 "%EDITOR%") else (python "%EDITOR%")
if errorlevel 1 (
    echo.
    echo Prompt Editor ended with an error.
    pause
)
endlocal

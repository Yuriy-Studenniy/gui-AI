@echo off
setlocal
set "ROOT=%~dp0..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "VIEWER=%~dp0memory_viewer.py"
set "DB=%ROOT%\personal_experience.sqlite3"

cd /d "%ROOT%"

where py >nul 2>nul
if not errorlevel 1 (
    py -3 "%VIEWER%" --db "%DB%"
) else (
    python "%VIEWER%" --db "%DB%"
)

if errorlevel 1 (
    echo.
    echo Memory Viewer ended with an error.
    pause
)
endlocal

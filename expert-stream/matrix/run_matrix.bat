@echo off
setlocal EnableExtensions
rem ============================================================================
rem  Step 0 benchmark matrix - launcher
rem
rem  Usage:  run_matrix.bat [wave]     wave = 1|2|3|4|all   (default: all)
rem  See README.md for the plan and the abort protocol.
rem
rem  Results: expert-stream\matrix\results\<row_id>\
rem  The driver is resumable: rows with a valid metrics.json are skipped.
rem ============================================================================
set ROOT=D:\AI\llama.cpp
set MAT=%ROOT%\expert-stream\matrix
set WAVE=%1
if "%WAVE%"=="" set WAVE=all

echo === matrix wave %WAVE% - preflight ===
powershell -NoProfile -ExecutionPolicy Bypass -File "%MAT%\matrix_preflight.ps1"
if errorlevel 1 (
    echo.
    echo *** preflight failed - aborting ***
    pause
    exit /b 1
)

echo.
echo === starting driver (wave %WAVE%) ===
echo This runs for hours. Do not close this window.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%MAT%\matrix_driver.ps1" -Wave %WAVE%
set RC=%ERRORLEVEL%
echo.
if %RC% equ 0 (
    echo === campaign done - results in %MAT%\results ===
) else (
    echo === driver exited with code %RC% ===
    echo Check %MAT%\results\ABORT.txt and the row log of the failing row.
)
pause
endlocal
exit /b %RC%

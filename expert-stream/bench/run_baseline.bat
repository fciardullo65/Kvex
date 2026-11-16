@echo off
setlocal EnableExtensions
rem ============================================================================
rem  Phase 2 baseline benchmark - Qwen3.8-Flash-Next UD-IQ4_XS (93.67 GB)
rem
rem  Run this from a console (double-click works; the window stays open).
rem
rem  PREREQUISITE: the baseline needs ~26-28 GB of FREE VRAM across the two
rem  GPUs. If another llama-server/llama-cli is running on the GPUs (e.g. the
rem  agent's own inference server), it will not leave enough room and the model
rem  will fail to load. Stop it first, or lower MOE_MIB below. The batch
rem  detects other llama processes and warns, then aborts early if the first
rem  run fails to load.
rem
rem  Everything is written to: expert-stream\bench\results\<timestamp>\
rem    summary.txt         - key numbers of every run (times, MoE cache stats)
rem    vram_start.txt      - nvidia-smi GPU state at start
rem    vram_procs.txt      - nvidia-smi compute apps at start (other llama procs)
rem    logs\*.log          - full output of every step
rem    reference\          - golden reference (deterministic text + perplexity)
rem    ram\*.csv           - RAM samples (1 Hz) during every run
rem    vram_end.txt        - nvidia-smi GPU state at end
rem    DONE.txt            - completion timestamp
rem
rem  Expected total time: ~60-90 min (11 model loads; the 70 GB scratch file
rem  is created only on the first run, ~5 min, then reused).
rem ============================================================================

set ROOT=D:\AI\llama.cpp
set BIN=%ROOT%\build-baseline\bin\Release
set MDL=D:\models\unsloth-UD-IQ4_XS
set MODEL=%MDL%\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf
set BENCH=%ROOT%\expert-stream\bench
set PROM=%BENCH%\prompts
set SCRATCH=%BENCH%\scratch\evict70.bin
set RUNDIR=%BENCH%\results
set PY=py -3

rem ---------------- tunable knobs (change here) ----------------
set MOE_MIB=20480
set CTX=8192
set N_PRED=256
set N_REGIME=2048
set N_REF=128
rem -------------------------------------------------------------

if not exist "%BIN%\llama-cli.exe" (
    echo ERROR: %BIN%\llama-cli.exe not found - build the baseline first
    exit /b 1
)
if not exist "%MODEL%" (
    echo ERROR: model not found: %MODEL%
    exit /b 1
)

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set TS=%%i
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format HH:mm:ss"') do set T0=%%i
set OUT=%RUNDIR%\%TS%
if not exist "%OUT%\logs" mkdir "%OUT%\logs"
if not exist "%OUT%\reference" mkdir "%OUT%\reference"
if not exist "%OUT%\ram" mkdir "%OUT%\ram"
set LOG=%OUT%\logs
set RAMD=%OUT%\ram

rem baseline config: all 48 MoE blocks on host, MoE cache on the GPUs, PLE lazy
rem -st = single turn: the console-UI cli would otherwise stay in the REPL
rem after the one-shot run and the batch would wait on it forever
rem -lv 4 = trace logs: the cli defaults to ERROR level, and this fork maps
rem src-level INFO (llama_moe_cache creation + hit/miss stats, model loader)
rem to verbosity 4 (common/log.cpp common_log_get_verbosity), so -lv 3 hides them
set ARGS_CLI=-ngl 99 -ncmoe 48 --moe-cache-mib %MOE_MIB% -lzm on -st -lv 4 -b 512 -ub 512 --temp 0 --repeat-penalty 1.0 -s 42
rem perplexity has no REPL, so no -st
set ARGS_PPL=-ngl 99 -ncmoe 48 --moe-cache-mib %MOE_MIB% -lzm on -lv 4 -b 512 -ub 512 --temp 0 --repeat-penalty 1.0 -s 42

rem ================= preflight =================
echo.
echo === baseline run %TS% (start %T0%) ===
echo config: %ARGS_CLI% -c %CTX%
echo.
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv > "%OUT%\vram_start.txt" 2>&1
type "%OUT%\vram_start.txt"
echo.
echo --- other GPU compute processes ---
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > "%OUT%\vram_procs.txt" 2>&1
type "%OUT%\vram_procs.txt"
findstr /C:"llama" "%OUT%\vram_procs.txt" >nul 2>&1
if not errorlevel 1 (
    echo.
    echo *** WARNING: other llama process on the GPUs - see vram_procs.txt ***
    echo *** They may not leave ~26 GB of free VRAM for the baseline. ***
    echo *** If the model fails to load, stop them or lower MOE_MIB, re-run. ***
    echo.
)
echo === baseline run %TS% === > "%OUT%\summary.txt"
echo start: %T0% >> "%OUT%\summary.txt"
type "%OUT%\vram_start.txt" >> "%OUT%\summary.txt"
echo. >> "%OUT%\summary.txt"
type "%OUT%\vram_procs.txt" >> "%OUT%\summary.txt"
echo. >> "%OUT%\summary.txt"
echo config: %ARGS_CLI% -c %CTX% >> "%OUT%\summary.txt"
echo.

rem ================= COLD =================
echo [1/4] COLD - evicting the file cache (70 GB scratch read), then 3 prompt runs
%PY% "%BENCH%\evict_cache.py" "%SCRATCH%" 70 > "%LOG%\cold_evict.log" 2>&1
type "%LOG%\cold_evict.log"
echo --- cold evict --- >> "%OUT%\summary.txt"
type "%LOG%\cold_evict.log" >> "%OUT%\summary.txt"
echo. >> "%OUT%\summary.txt"
call :run COLD p1_tech %N_PRED%
call :check_load "%LOG%\COLD_p1_tech.log"
if errorlevel 1 goto :load_failed
call :run COLD p2_code %N_PRED%
call :run COLD p3_ita %N_PRED%

rem ================= WARM =================
echo.
echo [2/4] WARM - same 3 runs, page cache hot
call :run WARM p1_tech %N_PRED%
call :run WARM p2_code %N_PRED%
call :run WARM p3_ita %N_PRED%

rem ================= REGIME =================
echo.
echo [3/4] REGIME - single %N_REGIME%-token run (MoE cache + page cache at steady state)
call :run REGIME p1_tech %N_REGIME%

rem ================= REFERENCE =================
echo.
echo [4/4] REFERENCE - deterministic golden output (%N_REF% tokens, temp 0) + perplexity
call :reference p1_tech
call :reference p2_code
call :reference p3_ita
type "%PROM%\p1_tech.txt" "%PROM%\p2_code.txt" "%PROM%\p3_ita.txt" > "%OUT%\reference\ppl_input.txt"
start /B powershell -NoProfile -ExecutionPolicy Bypass -File "%BENCH%\ram_sample.ps1" -Name llama-perplexity -PathPrefix "%BIN%" -OutCsv "%RAMD%\reference_ppl.csv" -MaxMinutes 15
rem -c 256: perplexity needs n_tokens >= 2*ctx, the input is 978 tokens
"%BIN%\llama-perplexity.exe" -m "%MODEL%" %ARGS_PPL% -c 256 -f "%OUT%\reference\ppl_input.txt" > "%OUT%\reference\ppl.txt" 2>&1
echo --- perplexity --- >> "%OUT%\summary.txt"
findstr /C:"ppl" /C:"fbs" "%OUT%\reference\ppl.txt" >> "%OUT%\summary.txt" 2>nul
echo. >> "%OUT%\summary.txt"

nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv > "%OUT%\vram_end.txt" 2>&1
type "%OUT%\vram_end.txt" >> "%OUT%\summary.txt"
echo. >> "%OUT%\summary.txt"
echo done: %TS% >> "%OUT%\summary.txt"
echo %DATE% %TIME% > "%OUT%\DONE.txt"

echo.
echo === done - results in %OUT% ===
echo.
pause
endlocal
exit /b 0

:run
rem %1 scenario, %2 prompt name, %3 n_predict
echo --- %1 %2 (n=%3) --- >> "%OUT%\summary.txt"
start /B powershell -NoProfile -ExecutionPolicy Bypass -File "%BENCH%\ram_sample.ps1" -Name llama-cli -PathPrefix "%BIN%" -OutCsv "%RAMD%\%1_%2.csv" -MaxMinutes 45
"%BIN%\llama-cli.exe" -m "%MODEL%" %ARGS_CLI% -c %CTX% -f "%PROM%\%2.txt" -n %3 > "%LOG%\%1_%2.log" 2>&1
rem the console UI prints "[ Prompt: X t/s | Generation: Y t/s ]" instead of the classic timings lines
findstr /C:"[ Prompt:" /C:"llama_moe_cache" "%LOG%\%1_%2.log" >> "%OUT%\summary.txt" 2>nul
exit /b 0

:reference
rem %1 prompt name
echo --- reference %1 --- >> "%OUT%\summary.txt"
start /B powershell -NoProfile -ExecutionPolicy Bypass -File "%BENCH%\ram_sample.ps1" -Name llama-cli -PathPrefix "%BIN%" -OutCsv "%RAMD%\reference_%1.csv" -MaxMinutes 15
"%BIN%\llama-cli.exe" -m "%MODEL%" %ARGS_CLI% -c %CTX% -f "%PROM%\%1.txt" -n %N_REF% > "%OUT%\reference\%1.txt" 2> "%LOG%\reference_%1.log"
findstr /C:"[ Prompt:" /C:"llama_moe_cache" "%LOG%\reference_%1.log" >> "%OUT%\summary.txt" 2>nul
exit /b 0

:check_load
rem %1 = logfile ; return errorlevel 1 if the run never completed a prompt eval
rem the console UI prints "[ Prompt: X t/s | Generation: Y t/s ]" on completion
findstr /C:"[ Prompt:" "%~1" >nul 2>&1
if errorlevel 1 (
    exit /b 1
)
exit /b 0

:load_failed
echo.
echo *** ERROR: the first run did not complete a prompt eval - see log: ***
echo     %LOG%\COLD_p1_tech.log
echo *** Most likely not enough free VRAM (stop the other llama process) ***
echo *** or lower MOE_MIB in this batch. Re-run once VRAM is free. ***
echo.
type "%LOG%\COLD_p1_tech.log"
echo.
echo %DATE% %TIME% FAILED (model load) > "%OUT%\DONE.txt"
pause
endlocal
exit /b 1

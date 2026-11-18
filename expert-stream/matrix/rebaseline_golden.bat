@echo off
setlocal EnableExtensions
rem Re-baseline matrix\golden\p1_golden.txt for the q8_0 KV config (one-time,
rem before the first campaign run after the KV dtype change).
set MAT=D:\AI\llama.cpp\expert-stream\matrix
powershell -NoProfile -ExecutionPolicy Bypass -File "%MAT%\rebaseline_golden.ps1"
echo.
pause

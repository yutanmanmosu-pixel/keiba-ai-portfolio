@echo off
rem Entry point for Windows Task Scheduler. No personal paths: repo root is resolved from this file location.
setlocal
cd /d "%~dp0.."
if not exist "logs" mkdir "logs"
".venv\Scripts\python.exe" "scripts\run_local_threshold_sweep_gate.py" >> "logs\umaren_v3_local_threshold_sweep_task.log" 2>&1

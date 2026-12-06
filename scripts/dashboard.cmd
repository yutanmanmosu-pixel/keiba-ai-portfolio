@echo off
chcp 65001 > nul
rem Smartphone dashboard (read-only): scripts\dashboard.cmd start / stop / status / start --demo
setlocal
cd /d "%~dp0.."
if not exist ".venv-dashboard\Scripts\python.exe" (
  echo .venv-dashboard がありません。README の「13.1 最初の準備」を実行してください。
  exit /b 1
)
".venv-dashboard\Scripts\python.exe" -m keiba_ai.dashboard.server %*
exit /b %ERRORLEVEL%

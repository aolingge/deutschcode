@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [提示] 还没有找到 .venv 运行环境，请先按 README.md 完成首次安装。
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 tools\check.py
pause

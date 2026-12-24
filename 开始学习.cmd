@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "Progress\学习进度.md" if exist "Progress\学习进度模板.md" copy /Y "Progress\学习进度模板.md" "Progress\学习进度.md" >nul
if not exist ".venv\Scripts\python.exe" (
  echo [提示] 还没有找到 .venv 运行环境。
  echo 请先按 README.md 的“从 GitHub 获取并首次安装”创建环境，再双击本文件。
  pause
  exit /b 1
)
set "PATH=%CD%\.venv\Scripts;%PATH%"
set "PYTHONUTF8=1"
set "JUPYTERLAB_SETTINGS_DIR=%CD%\.jupyter\settings"
set "JUPYTERLAB_WORKSPACES_DIR=%CD%\.jupyter\workspaces"
set "JUPYTER_PREFER_ENV_PATH=1"
".venv\Scripts\python.exe" -m jupyterlab --ip=127.0.0.1 --LabApp.default_url=/lab/tree/START.ipynb --ServerApp.log_level=ERROR %*
if errorlevel 1 pause

@echo off
cd /d "%~dp0"
set "PATH=%CD%\.venv\Scripts;%PATH%"
set "PYTHONUTF8=1"
set "JUPYTERLAB_SETTINGS_DIR=%CD%\.jupyter\settings"
set "JUPYTERLAB_WORKSPACES_DIR=%CD%\.jupyter\workspaces"
set "JUPYTER_PREFER_ENV_PATH=1"
".venv\Scripts\python.exe" -m jupyterlab --ip=127.0.0.1 --LabApp.default_url=/lab/tree/START.ipynb --ServerApp.log_level=ERROR %*
if errorlevel 1 pause


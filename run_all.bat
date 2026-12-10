@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title Language token study
cd /d "%~dp0experiment"
if not exist logs mkdir logs
if not exist logs\deps.ok (
  echo Installing Python packages, about 3-5 min...
  python -m pip install -q -r requirements.txt && echo ok> logs\deps.ok
)
python -u orchestrate.py
echo.
echo The study script stopped. To continue, double-click run_all.bat again.
pause

@echo off
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
cd /d "%~dp0"
call .venv\Scripts\activate.bat
if not exist logs mkdir logs
python scripts\predict_now.py > logs\predict_last.log 2>&1
type logs\predict_last.log
type logs\predict_last.log >> logs\predict.log
echo.
pause

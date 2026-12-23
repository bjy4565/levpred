@echo off
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
cd /d "%~dp0"
call .venv\Scripts\activate.bat
if not exist logs mkdir logs
python scripts\swing_now.py --auto > logs\swing_last.log 2>&1
echo [%date% %time%] 스윙 자동 실행 >> logs\swing.log
type logs\swing_last.log >> logs\swing.log

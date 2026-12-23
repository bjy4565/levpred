@echo off
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
call .venv\Scripts\activate.bat
echo [%date% %time%] collect_minute 시작 >> logs\minute.log
python scripts\collect_minute.py >> logs\minute.log 2>&1
echo [%date% %time%] 끝 >> logs\minute.log

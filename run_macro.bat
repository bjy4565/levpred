@echo off
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
call .venv\Scripts\activate.bat
echo [%date% %time%] collect_macro 시작 > logs\macro.log
python scripts\collect_macro.py >> logs\macro.log 2>&1
echo [%date% %time%] 끝 >> logs\macro.log

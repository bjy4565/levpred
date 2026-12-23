@echo off
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
call .venv\Scripts\activate.bat
echo [%date% %time%] collect_daily 시작 > logs\daily_corr.log
python scripts\collect_daily.py >> logs\daily_corr.log 2>&1
echo. >> logs\daily_corr.log
echo [%date% %time%] analyze_correlation 시작 >> logs\daily_corr.log
python scripts\analyze_correlation.py >> logs\daily_corr.log 2>&1
echo [%date% %time%] 끝 >> logs\daily_corr.log

@echo off
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
cd /d "%~dp0"
call .venv\Scripts\activate.bat
if not exist logs mkdir logs
echo [%date% %time%] 일일 갱신 시작 > logs\daily_update.log
echo 1/7 5분봉 갱신...
python scripts\collect_minute.py >> logs\daily_update.log 2>&1 || goto :fail
echo 1b/7 일봉 갱신...
python scripts\collect_daily.py >> logs\daily_update.log 2>&1 || goto :fail
echo 2/7 거시 지표 갱신...
python scripts\collect_macro.py >> logs\daily_update.log 2>&1 || goto :fail
echo 3/7 라벨...
python scripts\build_labels.py >> logs\daily_update.log 2>&1 || goto :fail
echo 4/7 변수...
python scripts\build_features.py >> logs\daily_update.log 2>&1 || goto :fail
python scripts\add_macro.py >> logs\daily_update.log 2>&1 || goto :fail
echo 5/7 모델 재학습...
python scripts\train_live.py >> logs\daily_update.log 2>&1 || goto :fail
echo 6/7 어제 예측 대조...
python scripts\reconcile.py >> logs\daily_update.log 2>&1 || goto :fail
python scripts\reconcile_swing.py >> logs\daily_update.log 2>&1 || goto :fail
echo 결과 화면 생성...
python scripts\make_report.py >> logs\daily_update.log 2>&1
echo 7/7 테스트...
python -m pytest -q tests >> logs\daily_update.log 2>&1
echo [%date% %time%] 끝 >> logs\daily_update.log
echo 완료. logs\daily_update.log 확인
if /i not "%1"=="auto" pause
exit /b 0
:fail
echo [%date% %time%] 실패 >> logs\daily_update.log
echo 실패! logs\daily_update.log 를 확인하세요
if /i not "%1"=="auto" pause
exit /b 1

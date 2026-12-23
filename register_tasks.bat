@echo off
chcp 65001 > nul
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0register_tasks.ps1" > logs\register.log 2>&1
type logs\register.log
echo.
echo 해제하려면 unregister_tasks.bat 실행
pause

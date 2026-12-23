@echo off
chcp 65001 > nul
powershell -NoProfile -Command "Unregister-ScheduledTask -TaskName LevPred_Predict -Confirm:$false; Unregister-ScheduledTask -TaskName LevPred_DailyUpdate -Confirm:$false; Unregister-ScheduledTask -TaskName LevPred_Swing -Confirm:$false; Write-Host '자동 실행 해제 완료'"
pause

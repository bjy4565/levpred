# 작업 스케줄러 등록 (한 번만 실행). register_tasks.bat 이 이 파일을 실행한다.
$ErrorActionPreference = "Stop"
$dir = $PSScriptRoot
$set = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 40)

# 예측: 매일 22:01~05:01 매시 1분 (서머타임 자동 대응, 해당 시각에 공개된 슬롯만 기록)
$times = "22:01","23:01","00:01","01:01","02:01","03:01","04:01","05:01"
$trig = $times | ForEach-Object { New-ScheduledTaskTrigger -Daily -At $_ }
$act = New-ScheduledTaskAction -Execute "cmd.exe" -Argument ('/c start "" /min "' + $dir + '\run_predict_auto.bat"') -WorkingDirectory $dir
Register-ScheduledTask -TaskName "LevPred_Predict" -Trigger $trig -Action $act -Settings $set -Description "졸작 예측 자동 실행" -Force | Out-Null

# 스윙 판단: 장 마감 약 30분 전 (겨울 05:31 / 서머타임 04:31 / 조기폐장 02:31·01:31). 시간대 아니면 스크립트가 바로 종료
$st = "01:31","02:31","04:31","05:31" | ForEach-Object { New-ScheduledTaskTrigger -Daily -At $_ }
$act3 = New-ScheduledTaskAction -Execute "cmd.exe" -Argument ('/c start "" /min "' + $dir + '\run_swing_auto.bat"') -WorkingDirectory $dir
Register-ScheduledTask -TaskName "LevPred_Swing" -Trigger $st -Action $act3 -Settings $set -Description "졸작 스윙 판단 기록(주문 없음)" -Force | Out-Null

# 일일 갱신: 매일 07:00 (PC가 꺼져 있었으면 켜진 뒤 실행)
$act2 = New-ScheduledTaskAction -Execute "cmd.exe" -Argument ('/c start "" /min "' + $dir + '\run_daily_update.bat" auto') -WorkingDirectory $dir
Register-ScheduledTask -TaskName "LevPred_DailyUpdate" -Trigger (New-ScheduledTaskTrigger -Daily -At "07:00") -Action $act2 -Settings $set -Description "졸작 데이터 갱신·재학습·대조" -Force | Out-Null

Get-ScheduledTask -TaskName "LevPred_*" | ForEach-Object {
  $i = $_ | Get-ScheduledTaskInfo
  Write-Host ("등록됨: " + $_.TaskName + "  다음 실행 " + $i.NextRunTime)
}

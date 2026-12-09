# Registers COUCH ROT Studio to run automatically in the background on Windows logon
$ProjectDir = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectDir ".venv\Scripts\python.exe"
$TaskName = "CouchRotStudio_3xDaily"

$Action = New-ScheduledTaskAction -Execute $PythonExe -Argument "-m src.scheduler" -WorkingDirectory $ProjectDir
$Trigger = New-ScheduledTaskTrigger -AtLogOn
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 5)

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Description "Couch Rot 3x/day (2 Couch Banter + 1 Rotating Live Band Gig) YouTube Shorts & TikTok Autonomous Factory" -Force
Write-Host "Registered Windows Scheduled Task '$TaskName'. Run 'Start-ScheduledTask -TaskName $TaskName' to start immediately."

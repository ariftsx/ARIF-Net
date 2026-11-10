# Opsional (Windows): daftarkan Task Scheduler agar pipeline OTOMATIS dilanjutkan setiap kali Anda login,
# misalnya sesudah listrik padam. Aman: bila semua tahap sudah selesai, run_all langsung keluar.
#   powershell -ExecutionPolicy Bypass -File scripts\install_autostart.ps1          (pasang)
#   powershell -ExecutionPolicy Bypass -File scripts\install_autostart.ps1 -Remove  (hapus)
param([switch]$Remove)
$name = "ARIF-Net resume pipeline"
if ($Remove) {
    Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Task '$name' dihapus."
    exit 0
}
$repo = Split-Path -Parent $PSScriptRoot
$action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$repo\run_all.bat`" >> `"$repo\logs\autostart.log`" 2>&1" -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Days 30)
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
Write-Host "Task '$name' terpasang: pipeline dilanjutkan otomatis setiap login. Hapus dengan -Remove bila selesai."

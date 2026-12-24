<#
.SYNOPSIS
    Install a Windows Scheduled Task to auto-start SubGen Web UI at user logon (no Admin required).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\autostart\install_windows.ps1
    powershell -ExecutionPolicy Bypass -File .\scripts\autostart\install_windows.ps1 -BindHost 127.0.0.1 -Port 8000
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"

$TaskName = "SubGenWebUI"
$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$SubgenExe = Join-Path $ProjectDir ".venv\Scripts\subgen.exe"

if (-not (Test-Path $SubgenExe)) {
    Write-Error "SubGen executable not found at: $SubgenExe`nPlease create .venv and install SubGen first (e.g. pip install -e '.[nvidia]' or '.[intel]')."
    exit 1
}

$SupportDir = Join-Path $env:LOCALAPPDATA "SubGen"
New-Item -ItemType Directory -Force -Path $SupportDir | Out-Null

$LauncherPath = Join-Path $SupportDir "start_subgen.ps1"
$LogPath = Join-Path $SupportDir "subgen-webui.log"
$ErrLogPath = Join-Path $SupportDir "subgen-webui.err.log"

$LauncherContent = @"
`$ErrorActionPreference = "Stop"
`$ProjectDir = '$($ProjectDir.Replace("'", "''"))'
`$SubgenExe = Join-Path `$ProjectDir ".venv\Scripts\subgen.exe"
`$LogPath = '$($LogPath.Replace("'", "''"))'
`$ErrLogPath = '$($ErrLogPath.Replace("'", "''"))'

# Wait up to 30 seconds in case the project is on a removable/external drive
for (`$i = 0; `$i -lt 15; `$i++) {
    if (Test-Path `$SubgenExe) { break }
    Start-Sleep -Seconds 2
}

if (-not (Test-Path `$SubgenExe)) {
    exit 0
}

Set-Location `$ProjectDir
Start-Process -FilePath `$SubgenExe ``
    -ArgumentList @("web", "--host", "$BindHost", "--port", "$Port", "--no-open") ``
    -WorkingDirectory `$ProjectDir ``
    -WindowStyle Hidden ``
    -RedirectStandardOutput `$LogPath ``
    -RedirectStandardError `$ErrLogPath
"@

Set-Content -Path $LauncherPath -Value $LauncherContent -Encoding UTF8

# Remove any existing task cleanly before registering the updated one
if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
}

$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$LauncherPath`""

$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Auto-start SubGen Web UI (http://${BindHost}:${Port}) on user logon." | Out-Null

Start-ScheduledTask -TaskName $TaskName

Write-Host "Installed and started Windows Scheduled Task '$TaskName'" -ForegroundColor Green
Write-Host "  Project:  $ProjectDir"
Write-Host "  Web UI:   http://${BindHost}:${Port}"
Write-Host "  Launcher: $LauncherPath"
Write-Host "  Logs:     $LogPath"
Write-Host "            $ErrLogPath"
Write-Host ""
Write-Host "To uninstall: powershell -ExecutionPolicy Bypass -File `"$PSScriptRoot\uninstall_windows.ps1`""

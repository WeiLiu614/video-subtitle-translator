<#
.SYNOPSIS
    Stop and remove the Windows Scheduled Task for SubGen Web UI.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\autostart\uninstall_windows.ps1
#>
$ErrorActionPreference = "Stop"

$TaskName = "SubGenWebUI"
$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$SupportDir = Join-Path $env:LOCALAPPDATA "SubGen"
$LauncherPath = Join-Path $SupportDir "start_subgen.ps1"

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Unregistered Windows Scheduled Task '$TaskName'" -ForegroundColor Green
} else {
    Write-Host "Scheduled Task '$TaskName' was not installed."
}

# Stop any running SubGen process launched from this project's .venv
$TargetExe = (Join-Path $ProjectDir ".venv\Scripts\subgen.exe").ToLower()
Get-CimInstance Win32_Process -Filter "Name = 'subgen.exe' OR Name = 'python.exe'" -ErrorAction SilentlyContinue |
    Where-Object {
        ($_.ExecutablePath -and $_.ExecutablePath.ToLower() -eq $TargetExe) -or
        ($_.CommandLine -and $_.CommandLine.ToLower().Contains($ProjectDir.ToLower()) -and $_.CommandLine.ToLower().Contains("subgen"))
    } |
    ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped running SubGen process (PID $($_.ProcessId))"
    }

if (Test-Path $LauncherPath) {
    Remove-Item -Path $LauncherPath -Force
    Write-Host "Removed launcher script: $LauncherPath"
}

Write-Host "Done. SubGen Web UI will no longer start automatically at logon."

# Open serial monitor for specified COM port
# Usage: .\scripts\monitor.ps1 -Port COM8
# Press Ctrl+] to exit monitor

param(
    [Parameter(Mandatory=$true)]
    [string]$Port
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir

Write-Host "=== Opening monitor on $Port ===" -ForegroundColor Cyan
Write-Host "Press Ctrl+] to exit" -ForegroundColor Gray

Push-Location $ProjectDir
try {
    idf.py -p $Port monitor
}
finally {
    Pop-Location
}

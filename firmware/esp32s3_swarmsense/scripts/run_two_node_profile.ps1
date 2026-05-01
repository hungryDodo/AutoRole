# Two-node profiling helper: guides the user through running sender + receiver
# simultaneously and capturing serial logs for later analysis.
#
# Usage:
#   .\scripts\run_two_node_profile.ps1 -SenderPort COM8 -ReceiverPort COM11
#   .\scripts\run_two_node_profile.ps1 -SenderPort COM8 -ReceiverPort COM11 -DurationSec 120 -OutDir .\my_logs
#
# Prerequisite: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

param(
    [Parameter(Mandatory=$true)]
    [string]$SenderPort,

    [Parameter(Mandatory=$true)]
    [string]$ReceiverPort,

    [int]$DurationSec = 60,

    [string]$OutDir = ".\logs"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$SenderLog = Join-Path $OutDir "sender_$Timestamp.log"
$ReceiverLog = Join-Path $OutDir "receiver_$Timestamp.log"
$SummaryJson = Join-Path $OutDir "summary_$Timestamp.json"

# Ensure output directory exists
if (-not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
    Write-Host "Created output directory: $OutDir" -ForegroundColor Green
}

# Detect whether idf.py is available (prefer it over miniterm)
$UseIdfMonitor = $false
try {
    $null = Get-Command idf.py -ErrorAction Stop
    $UseIdfMonitor = $true
}
catch {
    $UseIdfMonitor = $false
}

# Build the monitor commands based on available tooling
if ($UseIdfMonitor) {
    $MonitorCmdReceiver = "idf.py -p $ReceiverPort monitor"
    $MonitorCmdSender   = "idf.py -p $SenderPort monitor"
    $MonitorNote = "Using idf.py monitor (detected on PATH)."
}
else {
    $MonitorCmdReceiver = "python -m serial.tools.miniterm $ReceiverPort 115200 --raw"
    $MonitorCmdSender   = "python -m serial.tools.miniterm $SenderPort 115200 --raw"
    $MonitorNote = "idf.py not found on PATH; falling back to miniterm."
}

# Flash commands
$FlashCmdReceiver = Join-Path $ScriptDir "flash_receiver.ps1 -Port $ReceiverPort"
$FlashCmdSender   = Join-Path $ScriptDir "flash_sender.ps1 -Port $SenderPort"

# Tee-pipe variants for log capture
$TeeCmdReceiver = "$MonitorCmdReceiver | Tee-Object -FilePath `"$ReceiverLog`""
$TeeCmdSender   = "$MonitorCmdSender | Tee-Object -FilePath `"$SenderLog`""

# ── Print instructions ───────────────────────────────────────────────────────

Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  Two-Node Profiling  (sender=$SenderPort  receiver=$ReceiverPort)" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Duration : $DurationSec seconds" -ForegroundColor White
Write-Host "Logs dir : $OutDir" -ForegroundColor White
Write-Host "Monitor  : $MonitorNote" -ForegroundColor Gray
Write-Host ""

Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host "  STEP 1 — Flash both boards" -ForegroundColor Yellow
Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host ""
Write-Host "Open two separate PowerShell terminals and run:" -ForegroundColor White
Write-Host ""
Write-Host "  # Terminal 1 (Receiver):" -ForegroundColor Green
Write-Host "  cd $ProjectDir" -ForegroundColor White
Write-Host "  $FlashCmdReceiver" -ForegroundColor White
Write-Host ""
Write-Host "  # Terminal 2 (Sender):" -ForegroundColor Green
Write-Host "  cd $ProjectDir" -ForegroundColor White
Write-Host "  $FlashCmdSender" -ForegroundColor White
Write-Host ""

Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host "  STEP 2 — Start monitoring (after flashing completes)" -ForegroundColor Yellow
Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host ""
Write-Host "In the same two terminals, run:" -ForegroundColor White
Write-Host ""
Write-Host "  # Terminal 1 (Receiver):" -ForegroundColor Green
Write-Host "  cd $ProjectDir" -ForegroundColor White
Write-Host "  $TeeCmdReceiver" -ForegroundColor White
Write-Host ""
Write-Host "  # Terminal 2 (Sender):" -ForegroundColor Green
Write-Host "  cd $ProjectDir" -ForegroundColor White
Write-Host "  $TeeCmdSender" -ForegroundColor White
Write-Host ""

Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host "  STEP 3 — Wait $DurationSec seconds, then stop" -ForegroundColor Yellow
Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host ""
Write-Host "Let both boards run for $DurationSec seconds." -ForegroundColor White
Write-Host "This script will count down and remind you when time is up." -ForegroundColor White
Write-Host ""

# ── Countdown ────────────────────────────────────────────────────────────────

Write-Host "Press ENTER to start the $DurationSec-second countdown..." -ForegroundColor Yellow
Read-Host

$Remaining = $DurationSec
while ($Remaining -gt 0) {
    $Min = [math]::Floor($Remaining / 60)
    $Sec = $Remaining % 60
    $TimeStr = "{0}:{1:D2}" -f $Min, $Sec
    Write-Host "`r  Time remaining: $TimeStr  " -NoNewline -ForegroundColor Cyan

    Start-Sleep -Seconds 1
    $Remaining--
}

Write-Host ""
Write-Host ""
Write-Host "================================================================" -ForegroundColor Red
Write-Host "  TIME IS UP — Press Ctrl+C in BOTH terminals now!" -ForegroundColor Red
Write-Host "================================================================" -ForegroundColor Red
Write-Host ""

# ── Offer to run parser ──────────────────────────────────────────────────────

$ParseScript = Join-Path $ScriptDir "parse_profile_log.py"

Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host "  STEP 4 — Parse logs (optional)" -ForegroundColor Yellow
Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host ""
Write-Host "Log files:" -ForegroundColor White
Write-Host "  Receiver : $ReceiverLog" -ForegroundColor Gray
Write-Host "  Sender   : $SenderLog" -ForegroundColor Gray
Write-Host ""

if (Test-Path $ParseScript) {
    $ParseCmd = "python `"$ParseScript`" `"$ReceiverLog`" --sender-log `"$SenderLog`" --out `"$SummaryJson`""
    Write-Host "Run the parser now?  The command will be:" -ForegroundColor White
    Write-Host "  $ParseCmd" -ForegroundColor Gray
    Write-Host ""
    $Choice = Read-Host "Run parser? (Y/n)"
    if ($Choice -ne 'n' -and $Choice -ne 'N') {
        Write-Host ""
        Write-Host "Running parser..." -ForegroundColor Yellow
        Push-Location $ProjectDir
        try {
            Invoke-Expression $ParseCmd
            if ($LASTEXITCODE -eq 0) {
                Write-Host ""
                Write-Host "Summary written to: $SummaryJson" -ForegroundColor Green
            }
            else {
                Write-Host ""
                Write-Host "Parser exited with code $LASTEXITCODE" -ForegroundColor Red
            }
        }
        finally {
            Pop-Location
        }
    }
    else {
        Write-Host "Skipped. Run manually when ready:" -ForegroundColor Gray
        Write-Host "  cd $ProjectDir" -ForegroundColor Gray
        Write-Host "  $ParseCmd" -ForegroundColor Gray
    }
}
else {
    Write-Host "Parser script not found at: $ParseScript" -ForegroundColor Yellow
    Write-Host "Once you have parse_profile_log.py, run:" -ForegroundColor Gray
    Write-Host "  python `"$ParseScript`" `"$ReceiverLog`" --sender-log `"$SenderLog`" --out `"$SummaryJson`"" -ForegroundColor Gray
}

Write-Host ""
Write-Host "Done." -ForegroundColor Green

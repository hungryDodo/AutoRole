# Multi-rate ESP-NOW profiling helper
#
# Guides the user through building, flashing, and capturing serial logs at
# multiple send-interval settings, then parsing the results into a summary CSV.
#
# Usage:
#   .\scripts\run_multirate_profile.ps1 -SenderPort COM8 -ReceiverPort COM11
#   .\scripts\run_multirate_profile.ps1 -SenderPort COM8 -ReceiverPort COM11 `
#       -IntervalsMs "100,200,500" -DurationSec 60 -OutDir .\results
#
# Prerequisites:
#   - Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#   - flash_node.ps1 must support -BuildDir parameter (see note at STEP 1)
#   - Ports must be correct for your hardware

param(
    [Parameter(Mandatory=$true, HelpMessage="COM port for the sender board")]
    [string]$SenderPort,

    [Parameter(Mandatory=$true, HelpMessage="COM port for the receiver board")]
    [string]$ReceiverPort,

    [string]$IntervalsMs = "100,200,500,1000,5000",

    [int]$DurationSec = 30,

    [string]$OutDir = "artifacts\phase3_9\multirate"
)

$ErrorActionPreference = "Stop"
$intervals = $IntervalsMs -split "," | ForEach-Object { $_.Trim() }
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir
$FlashScript = Join-Path $ScriptDir "flash_node.ps1"
$ParseScript = Join-Path $ScriptDir "parse_profile_log.py"

# Ensure output directory exists
if (-not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
    Write-Host "Created output directory: $OutDir" -ForegroundColor Green
}

$ScriptDirResolved = Resolve-Path $ScriptDir
$OutDirResolved = Resolve-Path $OutDir

# ── Header ──────────────────────────────────────────────────────────────────

Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "           Multi-Rate ESP-NOW Profiling" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Sender port  : $SenderPort"
Write-Host "  Receiver port: $ReceiverPort"
Write-Host "  Intervals (ms): $IntervalsMs"
Write-Host "  Duration each: $DurationSec seconds"
Write-Host "  Output dir   : $OutDirResolved"
Write-Host ""

# ── Per-interval workflow ────────────────────────────────────────────────────

foreach ($interval in $intervals) {
    Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
    Write-Host "  Interval = ${interval}ms  ($([math]::Round(1000.0 / [int]$interval, 1)) Hz)" -ForegroundColor Yellow
    Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
    Write-Host ""

    # ── STEP 1: Build & flash sender with chosen interval ────────────────────
    Write-Host "--- STEP 1: Flash Sender (interval=${interval}ms) ---" -ForegroundColor Green
    Write-Host ""
    Write-Host "  IMPORTANT: flash_node.ps1 must support a -BuildDir parameter for"
    Write-Host "  per-interval build directories.  The intended command is:"
    Write-Host ""
    Write-Host "  & `"$FlashScript`" -Port $SenderPort -Role Sender -SendIntervalMs $interval -BuildDir build_sender_${interval}ms -Clean"
    Write-Host ""

    # Show the alternative manual approach
    Write-Host "  Alternative — build manually in two terminals:" -ForegroundColor White
    Write-Host ""
    Write-Host "  # Terminal 1 (Sender, interval=${interval}ms):" -ForegroundColor Green
    Write-Host "  cd $ProjectDir"
    Write-Host "  idf.py -B build_sender_${interval}ms -DAUTOROE_NODE_ROLE=SENDER -DSEND_INTERVAL_MS=$interval build flash -p $SenderPort"
    Write-Host ""
    Write-Host "  # Terminal 2 (Receiver):" -ForegroundColor Green
    Write-Host "  cd $ProjectDir"
    Write-Host "  idf.py -B build_receiver_${interval}ms -DAUTOROE_NODE_ROLE=RECEIVER build flash -p $ReceiverPort"
    Write-Host ""

    # ── STEP 2: Monitor / capture ────────────────────────────────────────────
    Write-Host "--- STEP 2: Monitor and capture logs ---" -ForegroundColor Green
    Write-Host ""
    Write-Host "  In two separate terminals, run:"
    Write-Host ""
    Write-Host "  # Terminal 1 (Sender):" -ForegroundColor Green
    Write-Host "  python -m serial.tools.miniterm $SenderPort 115200 | Tee-Object -FilePath `"$OutDirResolved\sender_${interval}ms.log`""
    Write-Host ""
    Write-Host "  # Terminal 2 (Receiver):" -ForegroundColor Green
    Write-Host "  python -m serial.tools.miniterm $ReceiverPort 115200 | Tee-Object -FilePath `"$OutDirResolved\receiver_${interval}ms.log`""
    Write-Host ""

    # ── STEP 3: Countdown / wait ─────────────────────────────────────────────
    Write-Host "--- STEP 3: Let both boards run for $DurationSec seconds ---" -ForegroundColor Green
    Write-Host ""
    Write-Host "  When ready, press Ctrl+C in both terminals to stop capture."
    Write-Host ""

    # Interactive countdown (prompt user for each interval)
    $Input = Read-Host "Press ENTER to start the ${DurationSec}s countdown (or type 'skip' to skip)"
    if ($Input -eq 'skip' -or $Input -eq 's') {
        Write-Host "  Skipping interval ${interval}ms." -ForegroundColor Gray
        continue
    }

    $Remaining = $DurationSec
    while ($Remaining -gt 0) {
        $Min = [math]::Floor($Remaining / 60)
        $Sec = $Remaining % 60
        Write-Host "`r  Time remaining: $($Min):$($Sec.ToString('D2'))  " -NoNewline -ForegroundColor Cyan
        Start-Sleep -Seconds 1
        $Remaining--
    }
    Write-Host ""
    Write-Host "  Time's up! Press Ctrl+C in both terminals now." -ForegroundColor Red
    Write-Host ""
    Write-Host "  (Press ENTER when you have stopped both captures to continue...)" -ForegroundColor Yellow
    Read-Host
    Write-Host ""
}

# ── STEP 4: Parse all logs ──────────────────────────────────────────────────

Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host "  STEP 4 — Parse all logs" -ForegroundColor Yellow
Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
Write-Host ""
Write-Host "  Run the following for each interval:"
Write-Host ""

$AggregateArgs = @()
foreach ($interval in $intervals) {
    $receiverLog = Join-Path $OutDirResolved "receiver_${interval}ms.log"
    $senderLog   = Join-Path $OutDirResolved "sender_${interval}ms.log"
    $jsonOut     = Join-Path $OutDirResolved "summary_${interval}ms.json"

    Write-Host "  python `"$ParseScript`" `"$receiverLog`" --sender-log `"$senderLog`" --out `"$jsonOut`"" -ForegroundColor Gray
    $AggregateArgs += @{ interval = $interval; receiver = $receiverLog; sender = $senderLog }
}

Write-Host ""
Write-Host "  Then aggregate into a single CSV with:"
Write-Host "  python -c ""import json, csv, sys; ..."" (manual step)" -ForegroundColor Gray
Write-Host ""
Write-Host "  To run the parser now on all captured logs, answer Y below."
Write-Host ""

$Choice = Read-Host "Run parser for all intervals now? (Y/n)"
if ($Choice -ne 'n' -and $Choice -ne 'N') {
    $AllResults = @()
    $AnyFailure = $false
    Push-Location $ProjectDir
    try {
        foreach ($entry in $AggregateArgs) {
            $recvLog = $entry.receiver
            $sendLog = $entry.sender
            $jsonOut = Join-Path $OutDirResolved "summary_$($entry.interval)ms.json"

            if (-not (Test-Path $recvLog)) {
                Write-Host "  WARNING: $recvLog not found, skipping." -ForegroundColor Yellow
                continue
            }

            Write-Host "  Parsing ${recvLog}..." -ForegroundColor Gray

            # Run parser -> JSON
            $jsonStr = & python $ParseScript $recvLog --sender-log $sendLog 2>&1
            if ($LASTEXITCODE -ne 0) {
                Write-Host "  ERROR: parser failed for $recvLog" -ForegroundColor Red
                $AnyFailure = $true
                continue
            }

            # Save individual JSON
            $jsonStr | Out-File -FilePath $jsonOut -Encoding utf8

            # Parse JSON string into object, enrich with interval
            try {
                $obj = $jsonStr | ConvertFrom-Json
                $obj | Add-Member -NotePropertyName "interval_ms" -NotePropertyValue ([int]$entry.interval) -Force
                $AllResults += $obj
            }
            catch {
                Write-Host "  ERROR: could not parse JSON output for $recvLog" -ForegroundColor Red
                $AnyFailure = $true
            }
        }
    }
    finally {
        Pop-Location
    }

    # Write aggregated CSV using Python (for access to export_summary_csv)
    $csvPath = Join-Path $OutDirResolved "multirate_summary.csv"
    $jsonAggPath = Join-Path $OutDirResolved "multirate_aggregated.json"

    # Convert PowerShell objects to JSON, then call Python to produce CSV
    $AllResultsJson = $AllResults | ConvertTo-Json -Depth 10
    $AllResultsJson | Out-File -FilePath $jsonAggPath -Encoding utf8

    $pythonScript = @"
import json, sys
from pathlib import Path
sys.path.insert(0, r'$ScriptDirResolved')
from parse_profile_log import export_summary_csv

with open(r'$jsonAggPath', 'r', encoding='utf-8') as f:
    results = json.load(f)

export_summary_csv(results, r'$csvPath')
print(f'Wrote {csvPath}')
"@

    $tempPy = Join-Path $env:TEMP "agg_csv_$([System.IO.Path]::GetRandomFileName()).py"
    try {
        $pythonScript | Out-File -FilePath $tempPy -Encoding utf8
        & python $tempPy
        if ($LASTEXITCODE -eq 0 -and (Test-Path $csvPath)) {
            Write-Host ""
            Write-Host "Aggregated CSV written to: $csvPath" -ForegroundColor Green
        }
        else {
            Write-Host "WARNING: CSV aggregation failed" -ForegroundColor Yellow
        }
    }
    finally {
        Remove-Item $tempPy -Force -ErrorAction SilentlyContinue
    }

    if ($AnyFailure) {
        Write-Host "Some parsers reported errors; check individual JSON files." -ForegroundColor Yellow
    }
}
else {
    Write-Host "Skipped.  Parse manually with:" -ForegroundColor Gray
    foreach ($entry in $AggregateArgs) {
        Write-Host "  python `"$ParseScript`" `"$entry.receiver`" --sender-log `"$entry.sender`" --out `"$jsonOut`"" -ForegroundColor Gray
    }
}

Write-Host ""
Write-Host "Done." -ForegroundColor Green

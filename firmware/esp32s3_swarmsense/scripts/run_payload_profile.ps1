# Payload-size ESP-NOW profiling helper
#
# Guides the user through building, flashing, and capturing serial logs at
# multiple payload byte sizes, then parsing the results into a summary CSV.
#
# Usage:
#   .\scripts\run_payload_profile.ps1 -SenderPort COM8 -ReceiverPort COM11
#   .\scripts\run_payload_profile.ps1 -SenderPort COM8 -ReceiverPort COM11 `
#       -PayloadBytes "32,64,128,256" -IntervalMs 500 -DurationSec 60 -OutDir .\results
#
# Prerequisites:
#   - Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#   - flash_node.ps1 must be available (see STEP 1 for manual alternatives)
#   - Ports must be correct for your hardware

param(
    [Parameter(Mandatory=$true, HelpMessage="COM port for the sender board")]
    [string]$SenderPort,

    [Parameter(Mandatory=$true, HelpMessage="COM port for the receiver board")]
    [string]$ReceiverPort,

    [string]$PayloadBytes = "32,64,128,256",

    [int]$IntervalMs = 1000,

    [int]$DurationSec = 30,

    [string]$OutDir = "artifacts\phase3_9\payload"
)

$ErrorActionPreference = "Stop"
$payloads = $PayloadBytes -split "," | ForEach-Object { $_.Trim() }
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
Write-Host "        Payload-Size ESP-NOW Profiling" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Sender port   : $SenderPort"
Write-Host "  Receiver port : $ReceiverPort"
Write-Host "  Payload bytes : $PayloadBytes"
Write-Host "  Fixed interval: ${IntervalMs} ms"
Write-Host "  Duration each : $DurationSec seconds"
Write-Host "  Output dir    : $OutDirResolved"
Write-Host ""

# ── Per-payload-size workflow ───────────────────────────────────────────────

foreach ($bytes in $payloads) {
    Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
    Write-Host "  Payload = ${bytes} bytes  (interval=${IntervalMs}ms)" -ForegroundColor Yellow
    Write-Host "─────────────────────────────────────────────────────────────────" -ForegroundColor DarkGray
    Write-Host ""

    # ── STEP 1: Build & flash sender with chosen payload size ────────────────
    Write-Host "--- STEP 1: Flash Sender (payload=${bytes}B) ---" -ForegroundColor Green
    Write-Host ""

    Write-Host "  Build + flash in two terminals using idf.py directly:"
    Write-Host ""
    Write-Host "  # Terminal 1 (Sender, payload=${bytes}B):" -ForegroundColor Green
    Write-Host "  cd $ProjectDir"
    Write-Host "  idf.py -B build_sender_${bytes}B -DAUTOROE_NODE_ROLE=SENDER -DPAYLOAD_BYTES=$bytes build flash -p $SenderPort"
    Write-Host ""
    Write-Host "  # Terminal 2 (Receiver):" -ForegroundColor Green
    Write-Host "  cd $ProjectDir"
    Write-Host "  idf.py -B build_receiver_${bytes}B -DAUTOROE_NODE_ROLE=RECEIVER build flash -p $ReceiverPort"
    Write-Host ""

    # ── STEP 2: Monitor / capture ────────────────────────────────────────────
    Write-Host "--- STEP 2: Monitor and capture logs ---" -ForegroundColor Green
    Write-Host ""
    Write-Host "  In two separate terminals, run:"
    Write-Host ""
    Write-Host "  # Terminal 1 (Sender):" -ForegroundColor Green
    Write-Host "  python -m serial.tools.miniterm $SenderPort 115200 | Tee-Object -FilePath `"$OutDirResolved\sender_${bytes}B.log`""
    Write-Host ""
    Write-Host "  # Terminal 2 (Receiver):" -ForegroundColor Green
    Write-Host "  python -m serial.tools.miniterm $ReceiverPort 115200 | Tee-Object -FilePath `"$OutDirResolved\receiver_${bytes}B.log`""
    Write-Host ""

    # ── STEP 3: Countdown / wait ─────────────────────────────────────────────
    Write-Host "--- STEP 3: Let both boards run for $DurationSec seconds ---" -ForegroundColor Green
    Write-Host ""
    Write-Host "  When ready, press Ctrl+C in both terminals to stop capture."
    Write-Host ""

    $Input = Read-Host "Press ENTER to start the ${DurationSec}s countdown (or type 'skip' to skip)"
    if ($Input -eq 'skip' -or $Input -eq 's') {
        Write-Host "  Skipping payload ${bytes}B." -ForegroundColor Gray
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

$AggregateArgs = @()
foreach ($bytes in $payloads) {
    $receiverLog = Join-Path $OutDirResolved "receiver_${bytes}B.log"
    $senderLog   = Join-Path $OutDirResolved "sender_${bytes}B.log"
    $jsonOut     = Join-Path $OutDirResolved "summary_${bytes}B.json"

    Write-Host "  python `"$ParseScript`" `"$receiverLog`" --sender-log `"$senderLog`" --out `"$jsonOut`"" -ForegroundColor Gray
    $AggregateArgs += @{ payload = $bytes; receiver = $receiverLog; sender = $senderLog }
}

Write-Host ""
Write-Host "  To run the parser now on all captured logs, answer Y below."
Write-Host ""

$Choice = Read-Host "Run parser for all payload sizes now? (Y/n)"
if ($Choice -ne 'n' -and $Choice -ne 'N') {
    $AllResults = @()
    $AnyFailure = $false
    Push-Location $ProjectDir
    try {
        foreach ($entry in $AggregateArgs) {
            $recvLog = $entry.receiver
            $sendLog = $entry.sender
            $jsonOut = Join-Path $OutDirResolved "summary_$($entry.payload)B.json"

            if (-not (Test-Path $recvLog)) {
                Write-Host "  WARNING: $recvLog not found, skipping." -ForegroundColor Yellow
                continue
            }

            Write-Host "  Parsing ${recvLog}..." -ForegroundColor Gray

            $jsonStr = & python $ParseScript $recvLog --sender-log $sendLog 2>&1
            if ($LASTEXITCODE -ne 0) {
                Write-Host "  ERROR: parser failed for $recvLog" -ForegroundColor Red
                $AnyFailure = $true
                continue
            }

            $jsonStr | Out-File -FilePath $jsonOut -Encoding utf8

            try {
                $obj = $jsonStr | ConvertFrom-Json
                $obj | Add-Member -NotePropertyName "payload_bytes" -NotePropertyValue ([int]$entry.payload) -Force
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

    $csvPath = Join-Path $OutDirResolved "payload_summary.csv"
    $jsonAggPath = Join-Path $OutDirResolved "payload_aggregated.json"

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
        $recvLog = $entry.receiver
        $sendLog = $entry.sender
        $jsonOut = Join-Path $OutDirResolved "summary_$($entry.payload)B.json"
        Write-Host "  python `"$ParseScript`" `"$recvLog`" --sender-log `"$sendLog`" --out `"$jsonOut`"" -ForegroundColor Gray
    }
}

Write-Host ""
Write-Host "Done." -ForegroundColor Green

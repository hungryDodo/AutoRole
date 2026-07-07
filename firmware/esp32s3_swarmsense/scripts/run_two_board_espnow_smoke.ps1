param(
  [string]$SenderPort="COM8",
  [string]$ReceiverPort="COM11",
  [int]$DurationSec=30
)
$ErrorActionPreference = "Stop"

# ESP-IDF environment
[Environment]::SetEnvironmentVariable('MSYSTEM', $null, 'Process')
[Environment]::SetEnvironmentVariable('MSYSTEM_CARCH', $null, 'Process')
[Environment]::SetEnvironmentVariable('MSYSTEM_PREFIX', $null, 'Process')
$env:IDF_PATH = 'C:\ProgramData\esp\v6.0.1\esp-idf'
$env:IDF_PYTHON_ENV_PATH = 'C:\Users\grwn\.espressif\python_env\idf6.0_py3.11_env'
$env:ESP_IDF_VERSION = '6.0.1'
$TOOLS = 'C:\Users\grwn\.espressif\tools'
$env:PATH = "$TOOLS\cmake\4.0.3\bin;$TOOLS\ninja\1.12.1;$TOOLS\xtensa-esp-elf\esp-15.2.0_20251204\xtensa-esp-elf\bin;" + $env:PATH

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$OutDir = Join-Path $Root "profile_logs"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$SenderLog = Join-Path $OutDir "sender_$Stamp.log"
$ReceiverLog = Join-Path $OutDir "receiver_$Stamp.log"

$IDF_PY = 'C:\Users\grwn\.espressif\python_env\idf6.0_py3.11_env\Scripts\python.exe'
$IDF_PY_SCRIPT = 'C:\ProgramData\esp\v6.0.1\esp-idf\tools\idf.py'

Write-Host "BUILD SENDER"
& $IDF_PY $IDF_PY_SCRIPT -B build_sender -DAUTOROE_NODE_ROLE=SENDER build
if ($LASTEXITCODE -ne 0) { throw "SENDER BUILD FAILED" }

Write-Host "BUILD RECEIVER"
& $IDF_PY $IDF_PY_SCRIPT -B build_receiver -DAUTOROE_NODE_ROLE=RECEIVER build
if ($LASTEXITCODE -ne 0) { throw "RECEIVER BUILD FAILED" }

Write-Host "FLASH RECEIVER $ReceiverPort"
& $IDF_PY $IDF_PY_SCRIPT -B build_receiver -p $ReceiverPort flash
if ($LASTEXITCODE -ne 0) { throw "RECEIVER FLASH FAILED" }

Write-Host "FLASH SENDER $SenderPort"
& $IDF_PY $IDF_PY_SCRIPT -B build_sender -p $SenderPort flash
if ($LASTEXITCODE -ne 0) { throw "SENDER FLASH FAILED" }

Write-Host "MONITOR RECEIVER/SENDER for $DurationSec seconds"
$recv = Start-Process powershell -ArgumentList "-NoProfile","-Command","Set-Location '$Root'; & '$IDF_PY' '$IDF_PY_SCRIPT' -B build_receiver -p $ReceiverPort monitor 2>&1 | Out-File '$ReceiverLog'" -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 3
$send = Start-Process powershell -ArgumentList "-NoProfile","-Command","Set-Location '$Root'; & '$IDF_PY' '$IDF_PY_SCRIPT' -B build_sender -p $SenderPort monitor 2>&1 | Out-File '$SenderLog'" -PassThru -WindowStyle Hidden
Start-Sleep -Seconds $DurationSec
Stop-Process -Id $send.Id -Force -ErrorAction SilentlyContinue
Stop-Process -Id $recv.Id -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2

Write-Host "SENDER_LOG=$SenderLog"
Write-Host "RECEIVER_LOG=$ReceiverLog"
Write-Host "DONE"

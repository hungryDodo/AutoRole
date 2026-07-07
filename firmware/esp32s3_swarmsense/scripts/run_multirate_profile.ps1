param(
  [string]$SenderPort="COM8",
  [string]$ReceiverPort="COM11",
  [string]$IntervalsMs="500,1000",
  [int]$DurationSec=20
)
$ErrorActionPreference = "Continue"
$Script = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "run_two_board_espnow_smoke.ps1"
foreach ($i in $IntervalsMs.Split(",")) {
  $i = $i.Trim()
  if ($i -eq "") { continue }
  Write-Host "=== MULTIRATE_INTERVAL_MS=$i ==="
  & $Script -SenderPort $SenderPort -ReceiverPort $ReceiverPort -DurationSec $DurationSec
  Start-Sleep -Seconds 5
}
Write-Host "MULTIRATE_PROFILE_DONE"

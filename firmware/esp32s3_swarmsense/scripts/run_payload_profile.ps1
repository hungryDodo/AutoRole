param(
  [string]$SenderPort="COM8",
  [string]$ReceiverPort="COM11",
  [string]$PayloadBytes="12,64",
  [int]$DurationSec=20
)
$ErrorActionPreference = "Continue"
Write-Host "Payload profile: payload sizes not runtime-configurable. Fixed 12B router_msg."
$Script = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "run_two_board_espnow_smoke.ps1"
foreach ($p in $PayloadBytes.Split(",")) {
  $p = $p.Trim()
  if ($p -eq "") { continue }
  Write-Host "=== PAYLOAD_BYTES=$p (fixed 12B) ==="
  & $Script -SenderPort $SenderPort -ReceiverPort $ReceiverPort -DurationSec $DurationSec
  Start-Sleep -Seconds 5
}
Write-Host "PAYLOAD_PROFILE_DONE"

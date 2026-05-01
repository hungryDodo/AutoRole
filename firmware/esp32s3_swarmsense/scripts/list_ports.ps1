# List available COM ports with USB device descriptions
# Usage: .\scripts\list_ports.ps1

Write-Host "=== Serial Ports ===" -ForegroundColor Cyan
python -m serial.tools.list_ports 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "pyserial not available, using WMI..." -ForegroundColor Yellow
    Get-PnpDevice -Class Ports -Status OK | Where-Object { $_.InstanceId -match "USB" } |
        Select-Object FriendlyName, InstanceId | Format-Table -AutoSize
}
Write-Host ""
Write-Host "Look for:" -ForegroundColor Green
Write-Host "  COMx | USB 串行设备 (VID:PID=303A:1001) = ESP32-S3 native USB-JTAG"
Write-Host "  COMx | USB-Enhanced-SERIAL CH343       = ESP32-S3 via CH343 converter"

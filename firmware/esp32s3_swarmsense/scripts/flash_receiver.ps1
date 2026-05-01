# Build and flash receiver firmware to specified COM port
# Usage: .\scripts\flash_receiver.ps1 -Port COM9
# Prerequisite: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

param(
    [Parameter(Mandatory=$true)]
    [string]$Port
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir

Write-Host "=== Building and Flashing RECEIVER to $Port ===" -ForegroundColor Cyan
Write-Host "Project: $ProjectDir" -ForegroundColor Gray

Push-Location $ProjectDir

try {
    # Set sdkconfig for receiver role
    # NOTE: This sdkconfig approach is a legacy fallback. The project now uses compile-time
    # #defines set via CMakeLists.txt (e.g., add_compile_definitions(AUTOROLE_RECEIVER)).
    # If sdkconfig does not contain these keys, the sed below is a no-op and that is fine.
    # Prefer building with `idf.py build` directly — the CMakeLists.txt handles the role.
    Write-Host "[1/3] Configuring receiver role..." -ForegroundColor Yellow
    $sdkconfigContent = Get-Content sdkconfig -ErrorAction SilentlyContinue
    if ($sdkconfigContent) {
        $sdkconfigContent = $sdkconfigContent -replace 'CONFIG_AUTOROE_ROLE_SENDER=y', 'CONFIG_AUTOROE_ROLE_SENDER=n'
        $sdkconfigContent = $sdkconfigContent -replace 'CONFIG_AUTOROE_ROLE_RECEIVER=n', 'CONFIG_AUTOROE_ROLE_RECEIVER=y'
        $sdkconfigContent | Set-Content sdkconfig
    }

    # Build
    Write-Host "[2/3] Building..." -ForegroundColor Yellow
    idf.py build
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Build failed!" -ForegroundColor Red
        exit 1
    }

    # Flash
    Write-Host "[3/3] Flashing to $Port..." -ForegroundColor Yellow
    idf.py -p $Port flash
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Flash failed!" -ForegroundColor Red
        exit 1
    }

    Write-Host ""
    Write-Host "=== Receiver flashed successfully to $Port ===" -ForegroundColor Green
    Write-Host "To monitor: idf.py -p $Port monitor" -ForegroundColor Gray
}
finally {
    Pop-Location
}

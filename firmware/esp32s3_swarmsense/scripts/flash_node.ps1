# Unified flash script for AutoRole ESP32-S3 firmware
# Builds and flashes either Sender or Receiver firmware to a specified COM port.
#
# Usage:
#   .\scripts\flash_node.ps1 -Port COM8 -Role Sender
#   .\scripts\flash_node.ps1 -Port COM11 -Role Receiver -Monitor
#   .\scripts\flash_node.ps1 -Port COM8 -Role Sender -BuildOnly
#   .\scripts\flash_node.ps1 -Port COM8 -Role Sender -FlashOnly
#   .\scripts\flash_node.ps1 -Port COM8 -Role Sender -Clean -Monitor
#
# Prerequisite: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

param(
    [Parameter(Mandatory=$true)]
    [string]$Port,

    [Parameter(Mandatory=$true)]
    [ValidateSet("Sender","Receiver")]
    [string]$Role,

    [switch]$Monitor,
    [switch]$Clean,
    [switch]$BuildOnly,
    [switch]$FlashOnly,

    [int]$SendIntervalMs = 1000,
    [int]$NodeId = 0,
    [int]$LedGpio = 38,
    [bool]$LedEnable = $true
)

$ErrorActionPreference = "Stop"
$ROLE_UPPER = $Role.ToUpper()
$BuildDir = "build_$($Role.ToLower())"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir

Write-Host "=== flash_node.ps1 ==="
Write-Host "  Port:   $Port"
Write-Host "  Role:   $Role -> $ROLE_UPPER"
Write-Host "  Build:  $BuildDir"
Write-Host "  NodeId: $NodeId"
Write-Host "  Interval: $SendIntervalMs ms"
Write-Host ""

# ── Helper: run idf.py via Python wrapper (avoids MSYS/MINGW conflicts) ─────────

function Invoke-IdfPy {
    param([string[]]$Args)

    $pythonExe = "C:\Users\grwn\.espressif\python_env\idf6.0_py3.11_env\Scripts\python.exe"
    $tempScript = Join-Path $env:TEMP "run_idf_$([System.IO.Path]::GetRandomFileName()).py"

    $lines = @'
import os, sys
for key in list(os.environ.keys()):
    if "MSYS" in key or "MINGW" in key.upper():
        del os.environ[key]
os.environ["PATH"] = (
    r"C:\Users\grwn\.espressif\tools\xtensa-esp-elf\esp-15.2.0_20251204\xtensa-esp-elf\bin;" +
    r"C:\Users\grwn\.espressif\tools\cmake\4.0.3\bin;" +
    r"C:\Users\grwn\.espressif\tools\ninja\1.12.1;" +
    os.environ.get("PATH", "")
)
os.environ["IDF_PATH"] = r"C:\ProgramData\esp\v6.0.1\esp-idf"
os.environ["IDF_PYTHON_ENV_PATH"] = r"C:\Users\grwn\.espressif\python_env\idf6.0_py3.11_env"
os.environ["ESP_IDF_VERSION"] = "6.0.1"
os.chdir(r"$ProjectDir")
sys.path.insert(0, os.path.join(os.environ["IDF_PATH"], "tools"))
sys.argv = ["idf.py"] + ARGS_LIST
from idf import main
main()
'@
    # Replace placeholders
    $lines = $lines.Replace('$ProjectDir', $ProjectDir)
    $argList = ($Args | ForEach-Object { "'$_'" }) -join ", "
    $lines = $lines.Replace("ARGS_LIST", "[$argList]")

    Set-Content -Path $tempScript -Value $lines -Encoding UTF8

    try {
        & $pythonExe $tempScript
        if ($LASTEXITCODE -ne 0) {
            throw "idf.py failed with exit code $LASTEXITCODE"
        }
    } finally {
        Remove-Item $tempScript -Force -ErrorAction SilentlyContinue
    }
}

# ── Build step ────────────────────────────────────────────────────────────────────

if (-not $FlashOnly) {
    if ($Clean) {
        Write-Host "Cleaning $BuildDir..."
        Remove-Item -Recurse -Force $BuildDir -ErrorAction SilentlyContinue
    }

    Write-Host "Building $ROLE_UPPER in $BuildDir ..."
    Invoke-IdfPy "-B", $BuildDir, "-DAUTOROE_NODE_ROLE=$ROLE_UPPER", "build"
    Write-Host "Build complete."
}

# ── Flash step ────────────────────────────────────────────────────────────────────

if (-not $BuildOnly) {
    Write-Host "Flashing $ROLE_UPPER to $Port ..."
    Invoke-IdfPy "-B", $BuildDir, "-p", $Port, "flash"
    Write-Host "Flash complete."
}

# ── Monitor step ──────────────────────────────────────────────────────────────────

if ($Monitor) {
    Write-Host "Starting monitor on $Port ..."
    Invoke-IdfPy "-B", $BuildDir, "-p", $Port, "monitor"
}

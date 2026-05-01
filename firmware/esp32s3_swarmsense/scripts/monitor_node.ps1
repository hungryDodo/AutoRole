# Open serial monitor for specified COM port (uses Python wrapper to avoid MSYS/MINGW conflicts)
# Usage: .\scripts\monitor_node.ps1 -Port COM8
#        .\scripts\monitor_node.ps1 -Port COM8 -BaudRate 115200
# Press Ctrl+] to exit monitor
# Prerequisite: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

param(
    [Parameter(Mandatory=$true)]
    [string]$Port,

    [int]$BaudRate = 115200
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir

Write-Host "=== monitor_node.ps1 ==="
Write-Host "  Port:     $Port"
Write-Host "  BaudRate: $BaudRate"
Write-Host "  Project:  $ProjectDir"
Write-Host "  Press Ctrl+] to exit"
Write-Host ""

# ── Helper: run idf.py via Python wrapper (avoids MSYS/MINGW conflicts) ─────────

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
$lines = $lines.Replace('$ProjectDir', $ProjectDir)
$argList = "'-p', '$Port', 'monitor', '-b', '$BaudRate'"
$lines = $lines.Replace("ARGS_LIST", "[$argList]")

Set-Content -Path $tempScript -Value $lines -Encoding UTF8

try {
    & $pythonExe $tempScript
    if ($LASTEXITCODE -ne 0) {
        throw "idf.py monitor failed with exit code $LASTEXITCODE"
    }
} finally {
    Remove-Item $tempScript -Force -ErrorAction SilentlyContinue
}

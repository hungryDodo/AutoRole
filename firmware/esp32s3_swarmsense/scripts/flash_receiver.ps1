# Thin wrapper: build and flash Receiver firmware
# Usage: .\scripts\flash_receiver.ps1 -Port COM11 [-Monitor] [-Clean] [-BuildOnly] [-FlashOnly]
# Prerequisite: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

param(
    [Parameter(Mandatory=$true)]
    [string]$Port,

    [switch]$Monitor,
    [switch]$Clean,
    [switch]$BuildOnly,
    [switch]$FlashOnly,

    [int]$SendIntervalMs = 1000,
    [int]$NodeId = 0,
    [int]$LedGpio = 38,
    [bool]$LedEnable = $true
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
& (Join-Path $ScriptDir "flash_node.ps1") @PSBoundParameters -Role Receiver

param(
    [int]$RoleSeconds = 30,
    [string]$Board = "nrf52840dk/nrf52840"
)

$ErrorActionPreference = "Stop"

if ($RoleSeconds -le 0) {
    throw "RoleSeconds must be greater than zero."
}

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$ApplicationDir = Join-Path $RepoRoot "firmware\nrf52840\power_profile"
$BuildDir = Join-Path $RepoRoot "firmware\nrf52840\build_power_profile"
$HexPath = Join-Path $BuildDir "zephyr\zephyr.hex"

Set-Location $RepoRoot

west build `
    -p always `
    -b $Board `
    $ApplicationDir `
    -d $BuildDir `
    -- `
    "-DAUTOROLE_PROFILE_POWER=1" `
    "-DAUTOROLE_POWER_ROLE_SECONDS=$RoleSeconds"

if (-not (Test-Path -LiteralPath $HexPath)) {
    throw "Build completed without the expected HEX file: $HexPath"
}

Write-Host "POWER_PROFILE_HEX=$HexPath"

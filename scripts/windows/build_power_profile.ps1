param(
    [int]$RoleSeconds = 30,
    [int]$BatchRepeats = 256,
    [string]$Board = "nrf52840dk/nrf52840"
)

$ErrorActionPreference = "Stop"

if ($RoleSeconds -le 0) {
    throw "RoleSeconds must be greater than zero."
}
if ($BatchRepeats -le 0) {
    throw "BatchRepeats must be greater than zero."
}

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$ApplicationDir = Join-Path $RepoRoot "firmware\nrf52840\power_profile"
$BuildDir = Join-Path $RepoRoot "firmware\nrf52840\build_power_profile"
$HexPath = Join-Path $BuildDir "zephyr\zephyr.hex"
$MarkerConfig = Join-Path $ApplicationDir "marker.conf"
$BuildManifestPath = Join-Path $BuildDir "power_profile_build_manifest.json"

Set-Location $RepoRoot

west build `
    -p always `
    -b $Board `
    $ApplicationDir `
    -d $BuildDir `
    -- `
    "-DAUTOROLE_PROFILE_POWER=1" `
    "-DAUTOROLE_POWER_ROLE_SECONDS=$RoleSeconds" `
    "-DAUTOROLE_POWER_BATCH_REPEATS=$BatchRepeats" `
    "-DAUTOROLE_POWER_GPIO_MARKERS=1" `
    "-DAUTOROLE_POWER_UART_MARKERS=0" `
    "-DEXTRA_CONF_FILE=$MarkerConfig"

if (-not (Test-Path -LiteralPath $HexPath)) {
    throw "Build completed without the expected HEX file: $HexPath"
}

$HexSha256 = (Get-FileHash -LiteralPath $HexPath -Algorithm SHA256).Hash.ToLowerInvariant()
$BuildManifest = [ordered]@{
    schema = "autorole.power-profile-build"
    schema_version = 1
    board = $Board
    hex_path = "zephyr/zephyr.hex"
    hex_sha256 = $HexSha256
    firmware_sha256 = $HexSha256
    operator_batch_contract = "operator_batch_v1"
    operator_batch_repeats = $BatchRepeats
    role_seconds = $RoleSeconds
    gpio_markers_enabled = $true
    uart_markers_enabled = $false
    logging_enabled = $false
}
$BuildManifest | ConvertTo-Json -Depth 4 | `
    Set-Content -LiteralPath $BuildManifestPath -Encoding UTF8

Write-Host "POWER_PROFILE_HEX=$HexPath"
Write-Host "POWER_PROFILE_HEX_SHA256=$HexSha256"
Write-Host "POWER_PROFILE_BUILD_MANIFEST=$BuildManifestPath"
Write-Host "POWER_PROFILE_BATCH_CONTRACT=operator_batch_v1"
Write-Host "POWER_PROFILE_BATCH_REPEATS=$BatchRepeats"

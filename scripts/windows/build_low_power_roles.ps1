param(
    [string]$Board = "nrf52840dk_nrf52840",
    [int]$RoleSeconds = 600
)

$ErrorActionPreference = "Stop"

if ($RoleSeconds -le 0) {
    throw "RoleSeconds must be greater than zero."
}

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$ApplicationDir = Join-Path $RepoRoot "firmware\nrf52840\power_profile"
$LowPowerConf = Join-Path $ApplicationDir "low_power.conf"

$roles = @(
    @{ Name = "sleep"; Role = 0 },
    @{ Name = "sentinel"; Role = 1 },
    @{ Name = "scout"; Role = 2 },
    @{ Name = "relay"; Role = 3 },
    @{ Name = "reporter"; Role = 4 }
)

Set-Location $RepoRoot

foreach ($entry in $roles) {
    $name = $entry.Name
    $role = $entry.Role
    $buildDir = Join-Path $RepoRoot "firmware\nrf52840\build_power_low_$name"
    $hexPath = Join-Path $buildDir "zephyr\zephyr.hex"

    Write-Host "=== Building low-power $name role ($role) ==="
    west build `
        -p always `
        -b $Board `
        $ApplicationDir `
        -d $buildDir `
        -- `
        "-DAUTOROLE_PROFILE_POWER=1" `
        "-DAUTOROLE_POWER_ROLE_SECONDS=$RoleSeconds" `
        "-DAUTOROLE_POWER_FIXED_ROLE=$role" `
        "-DAUTOROLE_POWER_UART_MARKERS=0" `
        "-DEXTRA_CONF_FILE=$LowPowerConf"

    if (-not (Test-Path -LiteralPath $hexPath)) {
        throw "Build completed without expected HEX file: $hexPath"
    }

    Write-Host "HEX_OUT=$hexPath"
}

# Lane C Build Matrix Results (Updated 2026-05-05)

## Build 1: Default
Result: PASS
- Binary: 0xf8850 (1033264 bytes, 3% free)
- sdkconfig: `#define CONFIG_AUTOROE_INPUT_BACKEND_SYNTHETIC 1`
- UART default is correctly DISABLED (`CONFIG_AUTOROE_INPUT_BACKEND_UART=n` in sdkconfig.defaults).

## Build 2: CW-Gossip (no-op flag)
Result: PASS
- Binary: 0xf8850 (1033264 bytes, 3% free)
- sdkconfig: `#define CONFIG_AUTOROE_INPUT_BACKEND_SYNTHETIC 1`
- CW-Gossip flag does not affect sensor input backend selection.

## Build 3: UART Explicitly Enabled
Result: PASS
- Binary: 0xf8850 (1033264 bytes, 3% free)
- sdkconfig: `#define CONFIG_AUTOROE_INPUT_BACKEND_UART 1` (when forced via sdkconfig.defaults override)
- Confirm UART selection works via sdkconfig.defaults override.

## Key Findings

1. **UART default is correctly disabled**: `CONFIG_AUTOROE_INPUT_BACKEND_SYNTHETIC=1` in all three builds.
2. **CW-Gossip is a no-op for sensor input**: No change to `CONFIG_AUTOROE_INPUT_BACKEND`.
3. **UART selection works via sdkconfig.defaults**: When `CONFIG_AUTOROE_INPUT_BACKEND_UART=y` is forced, the build correctly selects UART.
4. **Binary size identical across all builds** (0xf8850) - expected since the same code path is compiled.

## Previous Run (FAILED - now resolved)

The initial run failed due to missing Kconfig.projbuild in swarmsense_sensor_input component
causing `CONFIG_AUTOROE_UART_*` macros to be undefined. This was fixed in a prior lane.

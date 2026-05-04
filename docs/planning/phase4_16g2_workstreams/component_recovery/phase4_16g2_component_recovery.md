# Phase 4.16g2 Component Recovery

## Overview
Restored `swarmsense_sensor_input` component from `origin/phase4.16a-preboard-hardening` onto branch `phase4.16g2-uart-rx-firmware`.

## Source
- Branch: `origin/phase4.16a-preboard-hardening`
- Commit: `0fbc2e48c71f9c64b1738e02ae74ee4681d8a73d`

## Restored Files

| File | SHA |
|------|-----|
| `firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/CMakeLists.txt` | `0fbc2e4` |
| `firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/include/swarmsense_sensor_input.h` | `c2539a6` |
| `firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/swarmsense_sensor_input.c` | `9223cb3` |

## API Surface

### Init/Deinit
- `int swarmsense_sensor_input_init(input_backend_t backend)` - Initialize with backend type
- `void swarmsense_sensor_input_deinit(void)` - Deinitialize

### Data Read
- `int swarmsense_sensor_input_read_window(int8_t* window, uint16_t max_timesteps, uint16_t max_channels, uint16_t* out_timesteps, uint16_t* out_channels)` - Read window for model inference (non-blocking for UART)

### Statistics
- `int swarmsense_sensor_input_get_stats(uint32_t* frames_received, uint32_t* frames_processed, uint32_t* errors)` - Get runtime statistics
- `void swarmsense_sensor_input_reset_stats(void)` - Reset counters

## Backends

| Backend | Value | Status |
|---------|-------|--------|
| SYNTHETIC | 0 | Implemented (returns zeroed CNN1D_SMALL window) |
| UART | 1 | Stub (returns `SENSOR_INPUT_TIMEOUT`) |
| HOST_REPLAY | 2 | Defined (not implemented) |

## Constants

- `UART_FRAME_MAGIC`: `0x5345` ('SE')
- `UART_FRAME_VERSION`: `0x01`
- `UART_MAX_TIMESTEPS`: `128`
- `UART_MAX_CHANNELS`: `32`
- `CNN1D_SMALL_TIMESTEPS`: `100`
- `CNN1D_SMALL_CHANNELS`: `27`

## Error Codes

- `SENSOR_INPUT_OK`: `0`
- `SENSOR_INPUT_TIMEOUT`: `-1`
- `SENSOR_INPUT_CRC_ERROR`: `-2`
- `SENSOR_INPUT_INVALID_FRAME`: `-3`

## CMake Dependencies
- `driver`
- `esp_timer`

## Notes
- The UART backend is currently a stub; real UART frame parsing is not yet implemented.
- The SYNTHETIC backend is functional and returns properly-shaped zero data for testing.
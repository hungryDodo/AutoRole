# Phase 4.16g UART-RX Firmware Integration

## Overview

Ported firmware UART RX support into `phase4.16g-integrate-int8-uart` branch from prior swarmsense_sensor_input component.

## Source Material

Restored component from `origin/phase4.16a2-pamap2-cnn1d-artifact`.

## UART Frame Contract (from tools/autorole_uart_injector.py)

| Field       | Value                |
|-------------|----------------------|
| Magic       | 0x5354454C ("STEL")  |
| Total float32 | 10,812 bytes       |
| Total int8    | 2,712 bytes        |
| Header      | 8 bytes             |
| Payload     | 10,800 (float32) / 2,700 (int8) |
| CRC         | 4 bytes             |
| dtype_flag  | 0=float32, 1=int8   |

## Implementation

### Component Structure

```
firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/
  CMakeLists.txt
  include/swarmsense_sensor_input.h
  swarmsense_sensor_input.c
```

### Key Constants

```c
#define UART_FRAME_MAGIC          0x5354454C  // 'STEL'
#define UART_FRAME_VERSION       0x01
#define UART_DTYPE_FLOAT32       0
#define UART_DTYPE_INT8          1
#define UART_HEADER_BYTES        8
#define UART_CRC_BYTES           4
#define UART_PAYLOAD_LEN_FLOAT32 10800
#define UART_PAYLOAD_LEN_INT8    2700
#define UART_FRAME_LEN_FLOAT32   10812
#define UART_FRAME_LEN_INT8      2712
#define CNN1D_SMALL_TIMESTEPS     100
#define CNN1D_SMALL_CHANNELS      27
```

### UART Backend

- GPIO: TX=43, RX=44, Baud=921600
- Reads 8-byte header, validates magic and dtype
- Reads payload + 4-byte CRC
- Validates CRC32
- Copies float32 payload to int8 tensor (with clipping to [-1,1] -> [-128,127])
- Direct copy for int8 payload

### Build Configuration

CMake option `AUTOROE_INPUT_BACKEND`:
- `SYNTHETIC` (default) - returns zero window
- `UART` - reads real frames from UART

## Expected Logs

```
UART_FRAME_RX
UART_DTYPE=float32
UART_SHAPE=100x27
UART_PAYLOAD_LEN=10800
UART_CRC_OK
UART_COPY_TO_TENSOR_OK
UART_INVOKE_START
UART_INVOKE_DONE
invoke_us=XXXXX
```

## Error Handling

| Code                    | Meaning                |
|-------------------------|------------------------|
| SENSOR_INPUT_OK         | Success                |
| SENSOR_INPUT_TIMEOUT   | UART read timeout      |
| SENSOR_INPUT_CRC_ERROR  | CRC mismatch           |
| SENSOR_INPUT_INVALID_FRAME | Bad magic/dtype      |
| SENSOR_INPUT_DTYPE_MISMATCH | Not used in impl    |

# Phase 4.13 UART Firmware Design

## Overview
Prepare ESP32 firmware to receive real sensor windows via UART during Windows board session.

## Input Backend Architecture

The `swarmsense_sensor_input` component provides a pluggable input backend system:

| Backend | Enum Value | Purpose |
|---------|------------|---------|
| SYNTHETIC | 0 | Returns zero-filled synthetic window (testing) |
| UART | 1 | Reads real sensor data from UART |
| HOST_REPLAY | 2 | Reads from host replay buffer (future) |

## CNN1D_SMALL Input Shape

Model: **CNN1D_SMALL_INT8** (production default)
- **Input shape**: `[100, 27]` (timesteps x channels)
- **Data type**: `int8_t`
- **Total bytes**: 100 x 27 x 1 = 2700 bytes

## UART Wire Format

Frame layout (little-endian):

| Field | Offset | Size | Type | Description |
|-------|--------|------|------|-------------|
| magic | 0 | 2 | uint16_t | 0x5345 ('SE') |
| version | 2 | 1 | uint8_t | 0x01 |
| model_id | 3 | 1 | uint8_t | Model variant ID |
| seq | 4 | 2 | uint16_t | Frame sequence number |
| flags | 6 | 1 | uint8_t | Reserved |
| timesteps | 7 | 2 | uint16_t | Window timesteps |
| channels | 9 | 2 | uint16_t | Window channels |
| dtype | 11 | 1 | uint8_t | 0=int8, 1=int16, 2=float32 |
| payload_len | 12 | 2 | uint16_t | Payload bytes (excl header+CRC) |
| payload | 14 | payload_len | uint8_t[] | Sensor data |
| crc32 | 14+payload_len | 4 | uint32_t | CRC-32 (Castagnoli) over header+payload |

**Total frame size**: 14 + payload_len + 4 bytes

### Expected Payload Size
For CNN1D_SMALL with 100 timesteps x 27 channels of int8:
- `payload_len` = 100 x 27 x 1 = 2700
- **Total frame**: 14 + 2700 + 4 = **2718 bytes**

## Error Handling

| Error Code | Value | Condition |
|------------|-------|-----------|
| SENSOR_INPUT_OK | 0 | Success |
| SENSOR_INPUT_TIMEOUT | -1 | UART read timeout (non-blocking) |
| SENSOR_INPUT_CRC_ERROR | -2 | CRC mismatch |
| SENSOR_INPUT_INVALID_FRAME | -3 | Invalid magic/version/frame structure |

## Expected Logs

```
I (NNN) sensor_input: Sensor input initialized with backend=1
I (NNN) sensor_input: UART frame received: seq=1234, ts=100, ch=27
I (NNN) sensor_input: Frame CRC OK
I (NNN) sensor_input: Window ready for inference
E (NNN) sensor_input: UART timeout waiting for frame
E (NNN) sensor_input: CRC mismatch: expected 0xXXXXXXXX, got 0xYYYYYYYY
E (NNN) sensor_input: Invalid frame magic: 0xZZZZ
```

## Windows Board Test Steps

### Prerequisites
- ESP32-S3 board connected via USB-UART
- esptool.py or equivalent for flash
- UART baud rate: 921600

### Test Procedure

1. **Flash firmware**
   ```bash
   bash -lc 'source ~/esp/esp-idf/export.sh >/dev/null 2>&1; idf.py flash'
   ```

2. **Connect to UART** (use your assigned COM port)
   ```bash
   screen <COM_PORT> 921600
   # or
   python -m serial.tools.miniterm <COM_PORT> 921600
   ```

3. **Verify initialization**
   ```
   I (XXX) sensor_input: Sensor input initialized with backend=1
   ```

4. **Send test frame**
   - Construct a valid UART frame with magic=0x5345
   - Send at least one complete frame at 921600 baud

5. **Verify frame processing**
   ```
   I (NNN) sensor_input: UART frame received: seq=1, ts=100, ch=27
   I (NNN) sensor_input: Frame CRC OK
   ```

### Troubleshooting

| Symptom | Likely Cause |
|---------|--------------|
| No logs after init | UART not connected, wrong baud rate |
| `Invalid frame magic` | Host sending wrong format, endianness mismatch |
| `CRC mismatch` | Transmission error, corrupted data |
| `UART timeout` | Host not sending, flow control issue |

## Component Registration

The component must be added to `CMakeLists.txt`:
```cmake
idf_component_register(
    SRCS "swarmsense_sensor_input.c"
    INCLUDE_DIRS "include"
    REQUIRES driver esp_timer
)
```

## Files

- `components/swarmsense_sensor_input/CMakeLists.txt` - Component build config
- `components/swarmsense_sensor_input/include/swarmsense_sensor_input.h` - Public API
- `components/swarmsense_sensor_input/swarmsense_sensor_input.c` - Implementation

## Future Extensions

- **HOST_REPLAY backend**: For replaying recorded sensor data from host
- **Ring buffer**: For handling jitter in UART frame arrival
- **Multiple model support**: model_id field allows routing to different models
# Phase 4.16g2 UART Frame Contract

**Contract between host injector (`tools/autorole_uart_injector.py`) and ESP32 firmware (`swarmsense_sensor_input` component).**

---

## Binary Layout

### Header (8 bytes) — Host Injector Format

| Offset | Size | Field        | Type       | Value                              |
|--------|------|--------------|------------|------------------------------------|
| 0x00   | 2    | magic        | uint16 BE  | `0x5345` ('SE')                   |
| 0x02   | 1    | version      | uint8      | `0x01`                             |
| 0x03   | 1    | dtype_flag   | uint8      | `0` = float32, `1` = int8          |
| 0x04   | 2    | seq          | uint16 BE  | frame sequence number              |
| 0x06   | 2    | len          | uint16 BE  | payload length in bytes            |

**Struct:** `>HBBHH` (magic:H, version:B, dtype:B, seq:H, len:H)

### Payload

| dtype   | Shape           | Bytes  | Offset (start) |
|---------|-----------------|--------|----------------|
| float32 | [100, 27]       | 10800  | 0x08           |
| int8    | [100, 27]       | 2700   | 0x08           |

Row-major flatten: element [t,c] -> flat_index = t*27 + c

### CRC32 (4 bytes)

| Offset (float32) | Offset (int8) | Size | Field | Description |
|-------------------|---------------|------|-------|-------------|
| 0x2A68            | 0x0A9C        | 4    | crc   | CRC32 of header + payload |

### Total Frame Sizes

| dtype   | Header | Payload | CRC  | Total  |
|---------|--------|---------|------|--------|
| float32 | 8      | 10800   | 4    | 10812  |
| int8    | 8      | 2700    | 4    | 2712   |

---

## Contract Constants

| Constant               | Value  | Notes |
|------------------------|--------|-------|
| `UART_MAGIC`           | 0x5345 | 2 bytes, 'SE' |
| `UART_VERSION`         | 0x01   |        |
| `UART_DTYPE_FLOAT32`   | 0      |        |
| `UART_DTYPE_INT8`      | 1      |        |
| `UART_HEADER_BYTES`    | 8      |        |
| `UART_CRC_BYTES`       | 4      |        |
| `UART_PAYLOAD_LEN_FLOAT32` | 10800 | 100 * 27 * 4 |
| `UART_PAYLOAD_LEN_INT8` | 2700   | 100 * 27 * 1 |
| `UART_FRAME_LEN_FLOAT32` | 10812 | 8 + 10800 + 4 |
| `UART_FRAME_LEN_INT8`    | 2712   | 8 + 2700 + 4 |

### Shape Constants

| Constant          | Value |
|-------------------|-------|
| `CNN1D_SMALL_TIMESTEPS` | 100 |
| `CNN1D_SMALL_CHANNELS`  | 27  |

---

## CRC Algorithm

- **Function:** `zlib.crc32(data)` (standard IEEE CRC-32)
- **Range:** header (8 bytes) + payload (N bytes)
- **Output:** 4-byte big-endian uint32 appended after payload
- **Python implementation:**
  ```python
  import struct, zlib
  def compute_crc32(data):
      return struct.pack('>I', zlib.crc32(data) & 0xFFFFFFFF)
  ```

---

## Endianness

All multi-byte fields are **big-endian** (network byte order):
- `>` prefix in Python struct: `>H` = uint16 BE, `>I` = uint32 BE

---

## Critical Discrepancy with Firmware

**The firmware uses a 4-byte magic (`0x5354454C` "STEL"), while the host injector uses a 2-byte magic (`0x5345` "SE").**

### Host (tools/autorole_uart_injector.py)

```python
UART_MAGIC = 0x5345  # 'SE' — 2-byte
header = struct.pack('>HBBHH', ...)  # H=2bytes for magic
```

### Firmware (swarmsense_sensor_input.c)

```c
#define UART_FRAME_MAGIC   0x5354454C  // 'STEL' - 4-byte magic
// Reads 4 bytes as uint32 BE:
uint32_t magic = (s_uart_frame_buf[0] << 24) | (s_uart_frame_buf[1] << 16) |
                 (s_uart_frame_buf[2] << 8)  | s_uart_frame_buf[3];
```

### Firmware Header Read (8 bytes total)

| Offset | Size | Field   |
|--------|------|---------|
| 0     | 4    | magic   |
| 4     | 1    | version |
| 5     | 1    | dtype   |
| 6     | 2    | seq     |

The firmware reads magic as a 4-byte big-endian uint32, then version, dtype, and seq as separate bytes. This means the firmware expects:
- Bytes 0-3: magic (4 bytes)
- Byte 4: version
- Byte 5: dtype
- Bytes 6-7: seq (2 bytes big-endian)

But the host injector sends:
- Bytes 0-1: magic (2 bytes) — `0x5345`
- Byte 2: version
- Byte 3: dtype
- Bytes 4-5: seq (2 bytes)
- Bytes 6-7: len (2 bytes)

The host's layout has no separate `len` field in the header struct; it uses `>HBBHH` where the 5th argument is payload length. However, the firmware never reads a `len` field — it determines payload length from the `dtype` field.

### Firmware CRC

```c
static uint32_t compute_crc32(const uint8_t* data, size_t len) {
    return esp_crc32_le(0, data, len);  // little-endian CRC
}
```

Python:
```python
struct.pack('>I', zlib.crc32(data) & 0xFFFFFFFF)  # big-endian output
```

`esp_crc32_le` computes the same CRC as `zlib.crc32` (IEEE CRC-32) but output is in CPU endianness. When packed as `>I` (big-endian), the bytes are identical. So CRC should be consistent between host and firmware.

---

## Summary

| Property               | Host Injector | Firmware | Status |
|------------------------|---------------|----------|--------|
| Magic                  | 0x5345 (2B)   | 0x5354454C (4B) | **MISMATCH** |
| Header struct         | `>HBBHH` (8B) | magic(4)+ver(1)+dtype(1)+seq(2) | **MISMATCH** |
| dtype_flag values      | 0=f32, 1=i8   | 0=f32, 1=i8   | OK |
| Frame size float32     | 10812         | 10812        | OK |
| Frame size int8        | 2712          | 2712         | OK |
| CRC algorithm          | zlib.crc32    | esp_crc32_le  | OK (same polynomial) |
| CRC endianness (output)| big-endian    | little-endian (packed as BE) | OK |

**Action required:** Align magic and header format between host injector and firmware before integration testing.
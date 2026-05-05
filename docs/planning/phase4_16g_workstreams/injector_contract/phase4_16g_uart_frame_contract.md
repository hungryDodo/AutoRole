# Phase 4.16g UART Frame Contract

**Contract between host injector (tools/autorole_uart_injector.py) and ESP32 firmware.**

---

## Binary Layout (byte offsets)

### Header (8 bytes)

| Offset | Size | Field        | Type       | Value                              |
|--------|------|--------------|------------|------------------------------------|
| 0x00   | 2    | magic        | uint16 BE  | `0x5345` ('SE')                   |
| 0x02   | 1    | version      | uint8      | `0x01`                             |
| 0x03   | 1    | dtype_flag   | uint8      | `0` = float32, `1` = int8          |
| 0x04   | 2    | seq          | uint16 BE  | frame sequence number              |
| 0x06   | 2    | len          | uint16 BE  | payload length in bytes            |

### Payload

| dtype   | Shape           | Bytes  | Offset       |
|---------|-----------------|--------|--------------|
| float32 | [1, 100, 27]    | 10800  | 0x08 – 0x2A67 (inclusive) |
| int8    | [1, 100, 27]    | 2700   | 0x08 – 0x0A9B (inclusive) |

Row-major flatten: element [b,t,c] -> flat_index = b*2700 + t*27 + c

### CRC32 (4 bytes)

| Offset          | Size | Field | Type        | Description                        |
|-----------------|------|-------|-------------|------------------------------------|
| 0x2A68 – 0x2A6B | 4    | crc   | uint32 BE   | CRC32 of bytes 0x00 to 0x2A67 (header + payload) |

### Total Frame Sizes

| dtype   | Header | Payload | CRC  | Total  |
|---------|--------|---------|------|--------|
| float32 | 8      | 10800   | 4    | 10812  |
| int8    | 8      | 2700    | 4    | 2712   |

---

## CRC Algorithm

- **Function:** `zlib.crc32(data)` (standard CRC-32)
- **Range:** header (8 bytes) + payload (N bytes)
- **Output:** 4-byte big-endian uint32 appended after payload
- **No polynomial override** — standard IEEE CRC-32 used by zlib

---

## Endianness

All multi-byte fields are **big-endian** (network byte order):
- `>` prefix in Python struct: `>H` = uint16 BE, `>I` = uint32 BE

---

## Discrepancy with Task Context

The task description states `magic = 0x5354454C ("STEL")`. However, the actual code in `tools/autorole_uart_injector.py` uses:

```python
UART_MAGIC = 0x5345  # 'SE'
```

This is a 2-byte magic (`'SE'`), not 4 bytes (`'STEL'`). The discrepancy must be resolved before firmware implementation. Two options:

1. **Extend magic to 4 bytes** — change `UART_MAGIC = 0x5354454C`, update struct format from `>H` to `>I`
2. **Keep 2-byte magic** — firmware uses `0x5345`, doc updated accordingly

**This contract reflects the actual code (2-byte magic `0x5345`).**

---

## Model Names

| Model Name                    | dtype  | Shape     | Artifact Path |
|-------------------------------|--------|-----------|---------------|
| CNN1D_SMALL_PAMAP2_FLOAT32    | float32| [1,100,27]| firmware/.../cnn1d_small_pamap2/ |
| CNN1D_SMALL_PAMAP2_INT8_TF215 | int8   | [1,100,27]| firmware/.../cnn1d_small_pamap2_int8/ |

---

## Firmware Constants (to be defined)

Firmware should define:

```c
#define UART_FRAME_MAGIC          0x5345
#define UART_FRAME_VERSION        0x01
#define UART_FRAME_HDR_SIZE       8
#define UART_FRAME_CRC_SIZE       4
#define UART_FRAME_PAYLOAD_F32    10800   // 100*27*4
#define UART_FRAME_PAYLOAD_INT8   2700    // 100*27
#define UART_FRAME_SIZE_FLOAT32   10812   // 8+10800+4
#define UART_FRAME_SIZE_INT8      2712    // 8+2700+4
#define UART_DTYPE_FLOAT32         0
#define UART_DTYPE_INT8            1
```

---

## Python Reference Implementation

```python
import struct, zlib

UART_MAGIC = 0x5345
UART_VERSION = 0x01

def compute_crc32(data):
    return struct.pack('>I', zlib.crc32(data) & 0xFFFFFFFF)

def pack_uart_frame(seq, timesteps, channels, payload, dtype_flag=0):
    header = struct.pack('>HBBHH',
        UART_MAGIC,
        UART_VERSION,
        dtype_flag,
        seq,
        len(payload))
    crc_data = header + payload
    crc = compute_crc32(crc_data)
    return header + payload + crc
```

---

## Summary

- **Confirmed:** tools/autorole_uart_injector.py implements the contract
- **Confirmed:** float32 frame = 10812 bytes, int8 frame = 2712 bytes
- **Confirmed:** dtype_flag 0=float32, 1=int8
- **Confirmed:** CRC32 covers header + payload (not just payload)
- **Issue:** magic is 2 bytes (0x5345='SE'), not 4 bytes (0x5354454C='STEL')
- **Firmware:** No existing `uart_frame_t` struct found in firmware repo
- **Action required:** Align firmware magic constant with host (2-byte vs 4-byte decision needed)
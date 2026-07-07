# Phase 4.16g2 Host Injection — Dry Run Report

## Model Registry

The canonical model names for Phase 4.16g2 are:

| Canonical Name | Payload dtype | Payload Size | Frame Size (header+payload+crc) |
|---|---|---|---|
| `CNN1D_SMALL_PAMAP2_INT8_TF215` | int8 | 2,700 bytes (100×27×1) | 2,712 bytes |
| `CNN1D_SMALL_PAMAP2_FLOAT32` | float32 | 10,800 bytes (100×27×4) | 10,812 bytes |

Both names are accepted by `tools/autorole_uart_injector.py` via the `--model` argument (model name is used for informational display only; frame construction is governed entirely by `--payload-dtype` and the calculated payload size from `timesteps=100, channels=27`).

### Mapping

- `CNN1D_SMALL_PAMAP2_INT8_TF215` → dtype=int8, payload=2700 bytes
- `CNN1D_SMALL_PAMAP2_FLOAT32` → dtype=float32, payload=10800 bytes

## UART Frame Format

```
[magic:2][version:1][dtype_flag:1][seq:2][len:2][payload:N][crc32:4]
```

- magic = 0x5345 ('SE')
- version = 0x01
- dtype_flag: 0=float32, 1=int8
- seq = window index (big-endian uint16)
- len = payload byte count (big-endian uint16)
- crc = CRC32 of header + payload (big-endian uint32)

## Dry Run Results

### INT8: CNN1D_SMALL_PAMAP2_INT8_TF215

```
Dry run: frame would be 2712 bytes
  model=CNN1D_SMALL_PAMAP2_INT8_TF215, dtype=int8
  magic=0x5345, version=1, dtype_flag=1
  seq=0, shape=[100,27]
  payload_len=2700
  frame_header_bytes=8, crc_bytes=4
```

Verified: frame size = 8 + 2700 + 4 = 2712 bytes ✓

### Float32: CNN1D_SMALL_PAMAP2_FLOAT32

```
Dry run: frame would be 10812 bytes
  model=CNN1D_SMALL_PAMAP2_FLOAT32, dtype=float32
  magic=0x5345, version=1, dtype_flag=0
  seq=0, shape=[100,27]
  payload_len=10800
  frame_header_bytes=8, crc_bytes=4
```

Verified: frame size = 8 + 10800 + 4 = 10812 bytes ✓

## Command Reference

```bash
# INT8 dry-run
/opt/conda/bin/python tools/autorole_uart_injector.py \
  --subject 108 --window-index 0 \
  --model CNN1D_SMALL_PAMAP2_INT8_TF215 \
  --payload-dtype int8 --dry-run

# Float32 dry-run
/opt/conda/bin/python tools/autorole_uart_injector.py \
  --subject 108 --window-index 0 \
  --model CNN1D_SMALL_PAMAP2_FLOAT32 \
  --payload-dtype float32 --dry-run
```

## Notes

- Both model names work with the injector; the `--model` argument is purely informational and does not affect frame generation.
- Frame construction depends only on `--payload-dtype` (int8 or float32) and the fixed dimensions (100 timesteps × 27 channels).
- No COM port is required for dry-run mode.
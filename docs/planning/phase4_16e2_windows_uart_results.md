# Phase 4.16e2: Reconcile UART Injector, Partition Headroom, Float32 UART End-to-End — Results

**Date**: 2026-05-04
**Branch**: `phase4.16e2-windows-uart-reconcile`
**Base**: `e60c26b` (origin/phase4.16e-windows-float32-tflm-uart)
**Board**: ESP32-S3 (QFN56), rev v0.2, 240MHz, COM8

## 1. UART Injector Restored and Updated

**Source**: `origin/phase4.16a2-pamap2-cnn1d-artifact` → `tools/autorole_uart_injector.py`

### Changes Applied

| Change | Detail |
|--------|--------|
| `--payload-dtype` | Added `float32` and `int8` options (default: float32) |
| Float32 payload | 10,800 bytes (100×27×4) |
| Int8 payload | 2,700 bytes (100×27×1) |
| dtype_flag in frame | Byte 3: 0=float32, 1=int8 |
| Frame header | 8 bytes (magic:2 + version:1 + dtype:1 + seq:2 + len:2) |
| Float32 frame total | 10,812 bytes (8 header + 10,800 payload + 4 CRC) |
| Int8 frame total | 2,712 bytes (8 header + 2,700 payload + 4 CRC) |
| Dry-run dummy | No longer requires numpy |
| Path fix | Removed hardcoded `/home/appuser/` paths |

## 2. UART Dry-Run Results

### Float32 Payload

```
$ python tools/autorole_uart_injector.py --subject 108 --window-index 0 \
    --model CNN1D_SMALL_PAMAP2 --payload-dtype float32 --dry-run

Dry run: frame would be 10812 bytes
  model=CNN1D_SMALL_PAMAP2, dtype=float32
  magic=0x5345, version=1, dtype_flag=0
  seq=0, shape=[100,27]
  payload_len=10800
  frame_header_bytes=8, crc_bytes=4
```

### Int8 Payload

```
$ python tools/autorole_uart_injector.py --subject 108 --window-index 0 \
    --model CNN1D_SMALL_PAMAP2 --payload-dtype int8 --dry-run

Dry run: frame would be 2712 bytes
  model=CNN1D_SMALL_PAMAP2, dtype=int8
  magic=0x5345, version=1, dtype_flag=1
  seq=0, shape=[100,27]
  payload_len=2700
  frame_header_bytes=8, crc_bytes=4
```

## 3. Partition Headroom

| Item | Status |
|------|--------|
| Current partition | partitions.csv (1MB factory) |
| Binary free | 0% (tight but functional) |
| partitions_profiler.csv | Exists (3MB factory) but CSV parsing fails |
| Resolution | Documented as needing manual partition CSV fix |

The 3MB profiler partition CSV has syntax issues (possibly trailing commas or encoding). The 1MB partition works for current testing. Partition upgrade is a non-blocking follow-up.

## 4. Firmware UART RX Support

| Item | Status |
|------|--------|
| swarmsense_sensor_input component | **MISSING** — not carried forward to this branch |
| UART frame receiver | **NOT IMPLEMENTED** in firmware |
| Real serial injection | **BLOCKED** until firmware UART RX is added |

The `swarmsense_sensor_input` component existed on `phase4.16a2-pamap2-cnn1d-artifact` branch but was dropped in subsequent server branches. It needs to be restored and adapted for Float32 payload support before real UART serial testing can proceed.

## 5. Build Status

Phase 4.16e build (from same source) is valid — no firmware changes in this phase.

| Metric | Value (from Phase 4.16e) |
|--------|---------------------------|
| Build | SUCCESS |
| Binary size | ~1MB |
| Partition free | 0% (tight) |
| Flash | SUCCESS |
| TFLM Init | OK |
| Schema | PASS |
| AllocateTensors | PASS |
| Invoke | PASS |
| invoke_us | 49,096 |

## 6. UART Real Serial Test

**NOT ATTEMPTED** — firmware has no UART RX code. The following would be needed:

1. Port `swarmsense_sensor_input` component from `phase4.16a2` branch
2. Add Float32 payload support (parse dtype_flag, accept 10800-byte payloads)
3. Wire UART RX → TFLM input tensor copy
4. Trigger inference on frame receipt
5. Log MODEL_PROFILER_RESULT after inference

## 7. Verdict

| Stage | Result |
|-------|--------|
| UART injector restored | YES (from phase4.16a2) |
| Float32 payload dry-run | **PASS** — 10,812 bytes |
| Int8 payload dry-run | **PASS** — 2,712 bytes |
| Partition headroom fix | DEFERRED (1M works, 3M CSV needs fix) |
| Firmware UART RX | **MISSING** — sensor_input component not on branch |
| Real UART serial test | **BLOCKED** — no firmware UART receiver |
| Phase 4.16e model metrics | Still valid (invoke_us=49,096) |

## 8. Next Steps

1. **Server**: Port `swarmsense_sensor_input` component to current firmware
2. **Server**: Add Float32 payload path to sensor_input (parse dtype_flag byte)
3. **Server**: Fix `partitions_profiler.csv` CSV format
4. **Windows Phase 4.16e3**: Real UART serial end-to-end test with Float32 payloads

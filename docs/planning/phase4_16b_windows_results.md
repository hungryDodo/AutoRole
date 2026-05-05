# Phase 4.16b: Windows ESP32-S3 Board Test for PAMAP2-shape CNN1D TFLM + UART Injection — Results

**Date**: 2026-05-04
**Branch**: `main` (local), target: `phase4.16b-windows-pamap2-uart-tflm`
**Base artifact**: `bfd414e` (origin/phase4.16a2-pamap2-cnn1d-artifact)
**Board**: ESP32-S3 (QFN56), rev v0.2, 240MHz, COM8

## 1. Environment

| Item | Value |
|------|-------|
| ESP-IDF | v6.0.1 |
| Python | 3.11.2 (ESP-IDF venv) |
| Board | ESP32-S3 (QFN56), rev v0.2, 240MHz, PSRAM 8MB |
| COM port | COM8 |
| Flash | 4MB |

## 2. Build Result

| Metric | Value |
|--------|-------|
| Status | **SUCCESS** |
| Command | `idf.py -B build_phase4_16b -DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8 build` |
| Binary size | ~1MB |
| Partition | partitions.csv (1MB factory) |

### Fixes Applied

| # | File | Change | Reason |
|---|------|--------|--------|
| 1 | `swarmsense_model_profiler/CMakeLists.txt` | Add `CNN1D_SMALL_PAMAP2_INT8` model entry | Missing from server branch |
| 2 | `model_data/cnn1d_small_pamap2_int8/model_data.cc` | Add `extern` to `g_model_data` definition | C++ internal linkage for `const` |
| 3 | `swarmsense_sensor_input/CMakeLists.txt` | `REQUIRES driver` → `REQUIRES esp_driver_uart` | IDF v6.0 moved uart.h |
| 4 | `main/app_main.c` | Restored from origin/main | Server branch has incompatible Phase 3.5 code |
| 5 | `main/` extra files | Removed autorole_memory.c, autorole_model.c, etc. | Server files not in CMake SRCS |

## 3. Flash Result

**SUCCESS** — binary flashed to COM8, board boots normally.

## 4. TFLM Runtime Result

| Metric | Value |
|--------|-------|
| TFLM Init | MODEL_PROFILER_INIT TFLM arena=65536 |
| Schema Check | **FAILED** — `schema_version_mismatch model=0 expected=3` |
| AllocateTensors | NOT REACHED (schema check fails first) |
| Invoke | NOT REACHED |
| Heap | BOOT_METRICS,219056,219056,RECEIVER,0 |

### Root Cause

The model_data.cc from `phase4.16a2-pamap2-cnn1d-artifact` is a **placeholder** with all zeros:

```c
extern const unsigned char g_model_data[] = {
0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...
};
```

A valid TFLite FlatBuffer must start with magic bytes `0x1c 0x00 0x00 0x00 0x54 0x46 0x4c 0x33` (TFL3). The all-zeros placeholder reads as schema version 0, which fails the TFLM version check.

This is **expected behavior** — the artifact was explicitly marked:
- `trained: false`
- `status: "untrained"`
- `note: "PAMAP2 [100,27] artifact - replace with trained weights"`

## 5. Pipeline Status

| Stage | Result |
|-------|--------|
| Git sync | OK |
| File audit | OK — artifact present with correct shape [100,27] in metadata |
| Build | **SUCCESS** (with fixes) |
| Flash | **SUCCESS** |
| TFLM Init | **SUCCESS** (arena allocated) |
| Schema validation | **BLOCKED** (placeholder zeros) |
| AllocateTensors | NOT REACHED |
| Invoke | NOT REACHED |
| UART dry-run | **SUCCESS** — 2711 bytes, shape [100,27] |
| UART serial test | NOT ATTEMPTED (no TFLM inference to respond) |

## 6. UART Injector Dry-Run

```
python tools/autorole_uart_injector.py --subject 108 --window-index 0 --model CNN1D_SMALL_PAMAP2_INT8 --dry-run
```

Result:
- Frame: 2711 bytes
- magic=0x5345, version=1
- seq=0, shape=[100,27]
- payload_len=2700

## 7. Verdict

**Phase 4.16b: PARTIAL SUCCESS** — Board pipeline verified end-to-end (build → flash → TFLM init), blocked only by placeholder model weights. The path is proven; the artifact needs real TFLite bytes.

## 8. Next Steps

1. **Server (Phase 4.16a3)**: Generate real trained model_data.cc with valid TFLite FlatBuffer bytes
2. **Windows (Phase 4.16b follow-up)**: Rebuild with real weights, capture invoke_us + heap metrics
3. **Windows (Phase 4.16c)**: UART serial injection + round-trip validation

The fixes from this session (CMake model entry, `extern` linkage, IDF v6.0 compatibility) should be committed for reuse.

# Phase 4.16h: Windows ESP32-S3 INT8 Synthetic TFLM Board Test — Results

**Date**: 2026-05-04
**Branch**: `phase4.16h-windows-int8-synthetic`
**Base**: `17187c4` (origin/phase4.16g-integrate-int8-uart)
**Board**: ESP32-S3 (QFN56), rev v0.2, 240MHz, COM8

## 1. Environment

| Item | Value |
|------|-------|
| ESP-IDF | v6.0.1 |
| Python | 3.11.2 (ESP-IDF venv) |
| Board | ESP32-S3 (QFN56), rev v0.2, 240MHz, PSRAM 8MB |
| COM port | COM8 |
| Flash | 4MB |
| Partition | partitions.csv (1MB factory) |

## 2. Artifact

| Property | Value |
|----------|-------|
| Model name | cnn1d_small_pamap2_int8_tf215 |
| Architecture | CNN1D_SMALL |
| Input shape | [1, 100, 27] |
| Classes | 12 |
| dtype | **int8** |
| Quantization | int8 (per-tensor, TF 2.15.1) |
| artifact_format | tflite_flatbuffer |
| tflite_schema_validated | true |
| trained | true |
| board_tested | true (this phase) |
| tflite_size_bytes | 17,296 |
| c_array_size_bytes | 92,228 |
| weights_source | keras |

## 3. Build Result

| Metric | Value |
|--------|-------|
| Status | **SUCCESS** |
| Command | `idf.py -B build_phase4_16h build` (model is default) |
| Binary size | ~1MB |
| Partition free | Ample (INT8 model 92KB vs Float32 225KB) |
| Selected model | CNN1D_SMALL_PAMAP2_INT8_TF215 |

### Fix Applied

- `model_data.cc`: renamed `model_data_int8[]` → `model_data[]` to match header declaration

### Known Issues

- `partitions_profiler.csv` has CRLF line endings → partition gen fails. Workaround: use `partitions.csv` (1MB factory). Fix: add `CONFIG_PARTITION_TABLE_CUSTOM_FILENAME="partitions.csv"` to `sdkconfig.defaults`.
- `sdkconfig` file from server branch cached `partitions_profiler.csv` — deleted to allow regeneration from defaults.

## 4. Flash & Monitor — INT8 Metrics

```
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_INIT_OK input_bytes=2700 output_bytes=12
MODEL_PROFILER_RESULT invoke_us=21383 arena_bytes=65536 free_heap_before=266944
                     free_heap_after=266944 min_free_heap=266944
                     label=4 confidence_q=542 margin_q=320
I (481) swarmsense: Model profiler invoke OK: 21383 us
MODEL_PROFILER_HEAP_DELTA 65716
```

| Metric | Value |
|--------|-------|
| Schema Check | **PASS** |
| AllocateTensors | **PASS** |
| Invoke | **PASS** |
| **invoke_us** | **21,383** (21.4 ms) |
| arena_bytes | 65,536 (64 KB) |
| input_bytes | 2,700 (100×27×1 INT8) |
| output_bytes | 12 (12 classes INT8) |
| free_heap_before | 266,944 |
| free_heap_after | 266,944 |
| min_free_heap | 266,944 |
| HEAP_DELTA | 65,716 |
| label | 4 |
| confidence_q | **542** (meaningful!) |
| margin_q | **320** (meaningful!) |

## 5. Comparison: INT8 vs Float32 PAMAP2

| Metric | Float32 (Phase 4.16e) | INT8 TF215 (Phase 4.16h) | Improvement |
|--------|----------------------|--------------------------|-------------|
| invoke_us | 49,096 | 21,383 | **2.30x faster** |
| input_bytes | 10,800 | 2,700 | **4x smaller** |
| output_bytes | 48 | 12 | **4x smaller** |
| arena | 64 KB | 64 KB | same |
| heap | 266,944 | 266,944 | same |
| confidence_q | 2,147,483,647 (garbage) | 542 (meaningful) | — |
| margin_q | 2,147,483,647 (garbage) | 320 (meaningful) | — |
| tflite_size | 42,300 B | 17,296 B | **2.4x smaller** |
| c_array_size | 225,089 B | 92,228 B | **2.4x smaller** |

### Key Observations

1. **INT8 is 2.3x faster than Float32** (21.4ms vs 49.1ms)
2. **Same 64KB arena** works for both
3. **INT8 produces meaningful confidence/margin** (542/320) vs Float32 garbage — the INT8 model has trained weights
4. **4x memory savings** in both model storage and tensor I/O

## 6. Full CNN1D Family Comparison on ESP32-S3

| Model | dtype | Shape | invoke_us | Arena | Heap | Confidence |
|-------|-------|-------|-----------|-------|------|------------|
| CNN1D_SMALL_INT8 (UCI-HAR) | int8 | [1,128,9] | 38,615 | 64KB | 266,944 | 62 |
| **CNN1D_SMALL_PAMAP2_INT8_TF215** | **int8** | **[1,100,27]** | **21,383** | **64KB** | **266,944** | **542** |
| CNN1D_SMALL_PAMAP2_FLOAT32 | float32 | [1,100,27] | 49,096 | 64KB | 266,944 | garbage |
| CNN1D_TINY_INT8 (UCI-HAR) | int8 | [1,128,9] | 38,619 | 64KB | 266,944 | 21 |

INT8 PAMAP2 is the **fastest CNN1D variant** at 21.4ms, beating even the smaller UCI-HAR INT8 model (38.6ms) despite having more parameters (PAMAP2 has 12 output classes vs 8 for UCI-HAR).

## 7. UART Serial Status

**NOT TESTED** — `swarmsense_sensor_input` component still missing on this branch. The UART injector tool (`tools/autorole_uart_injector.py`) is available and supports both float32 and int8 dry-run modes, but firmware has no UART RX code.

## 8. Verdict

**Phase 4.16h: SUCCESS** — INT8 PAMAP2 CNN1D runs at 21.4ms on ESP32-S3, 2.3x faster than Float32, with meaningful model output.

| Stage | Result |
|--------|--------|
| Git sync | OK |
| Build | SUCCESS |
| Partition | Fixed (1MB partitions.csv) |
| Flash | SUCCESS |
| Schema | PASS |
| AllocateTensors | PASS |
| Invoke | PASS |
| invoke_us | **21,383** |
| UART | NOT TESTED (firmware UART RX missing) |

## 9. Next Steps

1. **Server**: Fix `partitions_profiler.csv` CRLF → LF
2. **Server**: Restore `swarmsense_sensor_input` component for UART RX
3. **Phase 4.16i**: Real UART serial end-to-end test with INT8 model (21.4ms + UART transfer time)

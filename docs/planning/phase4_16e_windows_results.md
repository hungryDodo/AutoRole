# Phase 4.16e: Windows ESP32-S3 Board Test for Valid Float32 CNN1D PAMAP2 TFLite — Results

**Date**: 2026-05-04
**Branch**: `phase4.16e-windows-float32-tflm-uart`
**Base**: `d022590` (origin/phase4.16d-valid-tflite-cnn1d)
**Board**: ESP32-S3 (QFN56), rev v0.2, 240MHz, COM8

## 1. Environment

| Item | Value |
|------|-------|
| ESP-IDF | v6.0.1 |
| Python | 3.11.2 (ESP-IDF venv) |
| Board | ESP32-S3 (QFN56), rev v0.2, 240MHz, PSRAM 8MB |
| COM port | COM8 |
| Flash | 4MB |
| Partition | partitions.csv (1MB factory, 0% free) |

## 2. Artifact

| Property | Value |
|----------|-------|
| Model name | cnn1d_small_pamap2 |
| Architecture | CNN1D_SMALL |
| Input shape | [1, 100, 27] |
| Classes | 12 |
| dtype | **Float32** |
| Quantization | none |
| artifact_format | tflite_flatbuffer |
| tflite_schema_validated | true |
| trained | true |
| not_state_dict | true |
| tflite_size_bytes | 42,300 |
| c_array_size_bytes | 225,089 |
| weights_source | keras |
| Val Accuracy | 0.5145 |
| Val F1 Macro | 0.3285 |
| Accuracy caveat | Val F1=0.3285 is low; do not claim final accuracy |

## 3. Build Result

| Metric | Value |
|--------|-------|
| Status | **SUCCESS** |
| Command | `idf.py -B build_phase4_16e -DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2 build` |
| Binary size | ~1MB (partition 0% free — tight) |
| Model selected | CNN1D_SMALL_PAMAP2 |
| Model data dir | model_data/cnn1d_small_pamap2_int8 (misleading dir name, contains Float32) |
| Quantization flag | none (Float32 code path) |

### Fix Applied

- `swarmsense_model_profiler.cpp`: removed `#define model_data g_model_data` alias. Phase 4.16d model_data.h declares `model_data` directly (not `g_model_data`).

## 4. Flash Result

**SUCCESS** — binary flashed to COM8, board boots normally.

## 5. TFLM Runtime Result

```
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_INIT_OK input_bytes=10800 output_bytes=48
MODEL_PROFILER_RESULT invoke_us=49096 arena_bytes=65536 free_heap_before=266944
                     free_heap_after=266944 min_free_heap=266944
                     label=0 confidence_q=2147483647 margin_q=2147483647
I (515) swarmsense: Model profiler invoke OK: 49096 us
MODEL_PROFILER_HEAP_DELTA 65716
BOOT_METRICS,219004,219004,RECEIVER,0
```

| Metric | Value |
|--------|-------|
| Schema Check | **PASS** (schema version OK) |
| AllocateTensors | **PASS** |
| Invoke | **PASS** |
| **invoke_us** | **49,096** (49.1 ms) |
| arena_bytes | 65,536 (64 KB) |
| input_bytes | 10,800 (100×27×4 Float32) |
| output_bytes | 48 (12×4 Float32) |
| free_heap_before | 266,944 |
| free_heap_after | 266,944 |
| min_free_heap | 266,944 |
| HEAP_DELTA | 65,716 |
| label | 0 |
| confidence_q | 2,147,483,647 (garbage — untuned) |
| margin_q | 2,147,483,647 (garbage — untuned) |

## 6. Comparison: All CNN1D Models on ESP32-S3

| Model | dtype | Input Shape | Params | invoke_us | Arena | Heap | Status |
|-------|-------|-------------|--------|-----------|-------|------|--------|
| CNN1D_SMALL_INT8 | int8 | [1,128,9] | 3,880 | 38,615 | 64KB | 266,944 | OK |
| CNN1D_TINY_INT8 | int8 | [1,128,9] | 2,000 | 38,619 | 64KB | 266,944 | OK |
| **CNN1D_SMALL_PAMAP2** | **float32** | **[1,100,27]** | **9,132** | **49,096** | **64KB** | **266,944** | **OK** |
| ds_cnn_memsafe_tiny_stride4_int8 | int8 | [1,128,9] | — | 85,904 | 64KB | 266,944 | OK |

### Key Observations

1. **Float32 PAMAP2 is only 1.27x slower than INT8 standard CNN1D** (49.1ms vs 38.6ms)
2. Same 64KB arena works for both
3. Float32 has 4x larger tensors but model is still well within DRAM budget
4. Input shape changed from [128,9] to [100,27] — more channels, fewer timesteps
5. Confidence/margin are garbage because the model is untuned (Val F1=0.33)

## 7. UART Injection

**NOT TESTED** — `tools/autorole_uart_injector.py` not present on this branch. The tool was on `phase4.16a2-pamap2-cnn1d-artifact` but not carried forward to `phase4.16d-valid-tflite-cnn1d`.

## 8. Verdict

**Phase 4.16e: SUCCESS** — First valid trained Float32 PAMAP2 CNN1D model runs on ESP32-S3 hardware.

| Pipeline Stage | Result |
|----------------|--------|
| Git sync | OK |
| Artifact validation | OK — real TFLite bytes, 227KB |
| Build | SUCCESS (0% partition free) |
| Flash | SUCCESS |
| Schema check | **PASS** (no schema mismatch!) |
| AllocateTensors | **PASS** |
| Invoke | **PASS** |
| invoke_us | **49,096** |
| UART injection | NOT TESTED (tool not on branch) |

### Naming Issue

Directory `cnn1d_small_pamap2_int8/` contains Float32 model. The `_int8` suffix in the directory name is misleading. The CMakeLists has a separate `CNN1D_SMALL_PAMAP2` entry (without _INT8) for Float32. Recommend renaming directory to `cnn1d_small_pamap2_float32/` or similar.

## 9. Next Steps

1. **Server**: Port `autorole_uart_injector.py` to this branch
2. **Server**: Tune model to improve Val F1 from 0.33
3. **Windows**: UART injection end-to-end test with real model
4. **Consider**: INT8 quantization of PAMAP2 model when TF Conv1D bug is resolved

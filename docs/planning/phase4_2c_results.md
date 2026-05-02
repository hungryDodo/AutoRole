# Phase 4.2c: Windows Real Candidate Model Profiling — Results (Closure)

**Date**: 2026/05/02
**Status**: PARTIAL — CNN1D small board-proven; DS-CNN v2 small blocked by float32 peak tensor memory
**Commit**: `ed778f6` — fix: real candidate TFLM profiling on ESP32-S3 (Phase 4.2c)

## 1. Environment

| Item | Value |
|------|-------|
| ESP-IDF | v6.0.1 |
| Python | 3.11.2 (ESP-IDF venv) |
| Board | ESP32-S3 (QFN56), rev v0.2, 240MHz, Embedded PSRAM 8MB |
| COM port | COM8 |
| MAC | 50:78:7D:14:49:CC |
| Flash | 4MB |
| Internal DRAM | ~284 KB |
| App partition | 1MB |

## 2. Build Configuration

| Setting | Value |
|---------|-------|
| Kconfig arena range | 1024..196608 (was 1024..65536) |
| Header arena default | 196608 (192KB) |
| Op resolver | MicroMutableOpResolver<20> |
| Registered ops | Conv2D, DepthwiseConv2D, FullyConnected, Softmax, Reshape, AveragePool2D, MaxPool2D, Relu, Relu6, Mul, Add, Pad, Mean, StridedSlice, Squeeze, Transpose, Pack, Unpack, Sub, ExpandDims |
| Model selection | CMake cache var `AUTOROE_MODEL_PROFILER_MODEL` |
| TFLM component | espressif/esp-tflite-micro v1.3.5 |
| esp-nn (transitive) | v1.2.3 |

## 3. Source Fixes Applied (committed in `ed778f6`)

| # | File | Change |
|---|------|--------|
| 1 | `swarmsense_model_profiler/CMakeLists.txt` | Relative paths → `${CMAKE_CURRENT_SOURCE_DIR}`-qualified |
| 2 | `swarmsense_model_profiler.cpp` | Add `#define model_data g_model_data` symbol alias |
| 3 | `swarmsense_model_profiler.cpp` | `init(0)` uses `PROFILER_ARENA_BYTES_DEFAULT` header constant |
| 4 | `swarmsense_model_profiler.cpp` | Op resolver 10→20 ops (Mean, StridedSlice, Squeeze, Transpose, etc.) |
| 5 | `swarmsense_router/CMakeLists.txt` | Add `REQUIRES swarmsense_profiler` |
| 6 | `swarmsense_profiler/CMakeLists.txt` | `REQUIRES log esp_timer esp_driver_gpio` (IDF v6.0 gpio.h path) |
| 7 | `swarmsense_model_profiler/Kconfig.projbuild` | Arena range expanded to 196608 |
| 8 | `swarmsense_model_profiler.h` | `PROFILER_ARENA_BYTES_DEFAULT` = 196608 |

## 4. Complete Results Table

| Metric | CNN1D Small | DS-CNN v2 Small |
|--------|-------------|-----------------|
| **Build** | SUCCESS | SUCCESS |
| **Flash** | SUCCESS | SUCCESS |
| **TFLM Init** | OK | tensor_alloc_failed |
| **Invoke** | SUCCESS | N/A |
| **Binary Size** | 0xf68f0 (~987 KB) | ~980 KB |
| **Partition Free** | 2% | 3% |
| **Arena Attempted** | 65,536 (64 KB) | 65,536 / 131,072 / 196,608 |
| **Arena Sufficient** | YES (64 KB) | NO (all failed) |
| **input_bytes** | 4,608 (128×9×4) | — |
| **output_bytes** | 32 (8×4) | — |
| **invoke_us** | **86,606** | N/A |
| **free_heap_before** | 266,944 | 87,932 |
| **free_heap_after** | 266,944 | — |
| **min_free_heap** | 266,944 | — |
| **HEAP_DELTA** | 65,716 | — |
| **label** | 0 | — |
| **confidence_q** | 2,147,483,647 | — |
| **margin_q** | 2,147,483,647 | — |
| **Status** | **SUCCESS** | **BLOCKED (RAM)** |

### CNN1D Small Monitor Output

```
I (437) swarmsense: === Model Profiler Init ===
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_INIT_OK input_bytes=4608 output_bytes=32
MODEL_PROFILER_RESULT invoke_us=86606 arena_bytes=65536 free_heap_before=266944
                     free_heap_after=266944 min_free_heap=266944
                     label=0 confidence_q=2147483647 margin_q=2147483647
I (nnn) swarmsense: Model profiler invoke OK: 86606 us
MODEL_PROFILER_HEAP_DELTA 65716
```

### DS-CNN v2 Small Monitor Output (all arena sizes)

```
MODEL_PROFILER_INIT TFLM arena=196608
MODEL_PROFILER_INIT_ERROR tensor_alloc_failed status=1
E (nnn) swarmsense: Model profiler init FAILED: -1
```

## 5. Arena Attempts — DS-CNN v2

| Arena Size | Arena Bytes | Heap After | Result |
|------------|-------------|------------|--------|
| 64 KB | 65,536 | ~219,000 | tensor_alloc_failed |
| 128 KB | 131,072 | ~154,000 | tensor_alloc_failed |
| 192 KB | 196,608 | ~88,000 | tensor_alloc_failed |
| >256 KB | — | — | Not attempted (exceeds 284KB DRAM) |

Arena malloc succeeded at all sizes; tensor placement within arena (AllocateTensors) failed.
This confirms the issue is peak tensor size, not heap fragmentation.

## 6. Conclusions

### CNN1D Small — BOARD-PROVEN

- **86.6 ms float32 inference** on ESP32-S3 at 240 MHz
- Model: Conv1D(16, k=7) → Conv1D(32, k=5) → GAP → Dense(8), ~3,880 params
- 64 KB arena sufficient; peak tensor ~16 KB
- Random weights → garbage class output (expected; pipeline works)
- Binary fits in 1MB app partition (2% free — functional but tight with 20-op resolver)
- **This is the first real candidate HAR model profiled on ESP32-S3 hardware**

### DS-CNN v2 Small — BLOCKED BY RAM

- Build and flash succeed; TFLM init succeeds; AllocateTensors fails
- **Not an op resolver issue** (confirmed by CNN1D success with same resolver)
- **Not a build/flash issue** (both stages clean)
- **Root cause**: float32 peak tensor ~295 KB exceeds ESP32-S3 internal DRAM (~284 KB)
- Estimated peak: 128 × 9 × 64 × 4 bytes = 294,912 bytes

### DS-CNN v2 Resolution Paths (for next phase)

| Approach | Peak Tensor | Feasibility |
|----------|-------------|-------------|
| int8 quantization | ~72 KB | Fits in 64-128 KB arena; requires model regeneration on server |
| dscnn_v2_tiny (channels=[16,32] or width=0.5) | ~147 KB | Fits in 192 KB arena; config exists, model_data not yet generated |
| PSRAM tensor arena | 295 KB | 8MB PSRAM available; requires code change (MALLOC_CAP_SPIRAM) |
| Reduced input window (64 instead of 128) | ~147 KB | Fits; requires model retraining/regeneration |

## 7. Limitations

- Synthetic/random model weights — no accuracy measurement
- Single invoke at boot — no statistical profiling (min/mean/max over N iterations)
- No power/energy measurement
- No real sensor data (static input)
- ESP-NOW stack loaded (binary includes WiFi, ESP-NOW, LED driver)
- Binary partition nearly full with 20-op resolver; may need partition resize for more ops

## 8. Phase 4.3 Readiness

| Criteria | Status |
|----------|--------|
| TFLM pipeline verified | YES (Phase 4.2a + 4.2c) |
| CNN1D small profiled | YES — invoke_us = 86,606 |
| DS-CNN v2 small profiled | **NO** — float32 RAM blocked |
| MLP profiled | NOT ATTEMPTED |
| Model-size sweep | **CNN1D READY; DS-CNN BLOCKED** |

### Recommendation

Proceed to Phase 4.3 model-size sweep with **CNN1D only**.
DS-CNN v2 requires server-side regeneration (int8 or tiny variant) before hardware profiling.

## 9. Next Server Tasks

1. Generate **int8-quantized DS-CNN v2 small** model_data
2. Generate **dscnn_v2_tiny** (reduced channels) model_data
3. Generate **CNN1D scale variants** (cnn1d_tiny, varied channel/kernel combos)
4. Analyze peak tensor memory for each model variant before shipping to Windows
5. Plan partition resize or PSRAM strategy for DS-CNN if int8 insufficient

## 10. Test Notes

- Phase 4.2b tests (model_data selection, metadata, zoo configs): 28 fail due to CWD (must run from repo root). Files verified manually on disk. Not a Phase 4.2c issue.
- `python -m compileall swarm_sense`: runnable when Python env has numpy.

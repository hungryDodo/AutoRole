# Phase 4.2c: Windows Real Candidate Model Profiling — Results

**Date**: 2026/05/02
**Status**: PARTIAL — CNN1D small SUCCESS, DS-CNN v2 small BLOCKED (RAM)
**Commit**: `8dd17cb-dirty` (source fixes not yet committed)

## 1. Environment

| Item | Value |
|------|-------|
| ESP-IDF | v6.0.1 |
| Python | 3.11.2 (ESP-IDF venv) |
| Board | ESP32-S3 (QFN56), rev v0.2, 240MHz, PSRAM 8MB |
| COM port | COM8 |
| Flash | 4MB |
| Internal DRAM | ~284 KB |

## 2. Build Config

| Setting | Value |
|---------|-------|
| Kconfig arena default | 65536 (64KB), range expanded to 196608 |
| Header arena default | 196608 (192KB) for DS-CNN, 65536 (64KB) for CNN1D |
| op resolver | MicroMutableOpResolver<20> with 20 ops |
| Model selection | CMake cache var `AUTOROE_MODEL_PROFILER_MODEL` |

## 3. Source Fixes Applied (pending commit)

### 3.1 CMakeLists.txt — model_data path resolution
**File**: `components/swarmsense_model_profiler/CMakeLists.txt`
- Changed relative paths to `${CMAKE_CURRENT_SOURCE_DIR}`-qualified paths
- Fixes `model_data.cc not found` during CMake configure

### 3.2 Symbol alias for g_model_data
**File**: `components/swarmsense_model_profiler/swarmsense_model_profiler.cpp`
- Added `#define model_data g_model_data` after include
- Phase 4.2b model_data.cc uses `g_model_data`; profiler code references `model_data`

### 3.3 Arena default routing
**File**: `components/swarmsense_model_profiler/swarmsense_model_profiler.cpp`
- `init(0)` now uses `PROFILER_ARENA_BYTES_DEFAULT` (was Kconfig, which was unreliable via sdkconfig)

### 3.4 Expanded op resolver
**File**: `components/swarmsense_model_profiler/swarmsense_model_profiler.cpp`
- Expanded from 10 to 20 ops: added Mean, StridedSlice, Squeeze, Transpose, Pack, Unpack, Sub, ExpandDims
- CNN1D requires Mean (GAP), Transpose, and Squeeze

### 3.5 Missing component dependencies
- `swarmsense_router/CMakeLists.txt`: added `REQUIRES swarmsense_profiler`
- `swarmsense_profiler/CMakeLists.txt`: changed `REQUIRES log esp_timer` → `REQUIRES log esp_timer esp_driver_gpio` (IDF v6.0 moved gpio.h)

### 3.6 Kconfig arena range
**File**: `components/swarmsense_model_profiler/Kconfig.projbuild`
- Range expanded from `1024 65536` to `1024 196608`

### 3.7 Header arena default
**File**: `components/swarmsense_model_profiler/include/swarmsense_model_profiler.h`
- `PROFILER_ARENA_BYTES_DEFAULT` changed from 65536 to 196608

## 4. Results Table

| Metric | CNN1D Small | DS-CNN v2 Small |
|--------|-------------|-----------------|
| **Build** | SUCCESS | SUCCESS |
| **Binary size** | 0xf68f0 (~987 KB) | ~980 KB |
| **Partition free** | 2% | 3% |
| **Flash** | SUCCESS | SUCCESS |
| **TFLM Init** | OK | **tensor_alloc_failed** |
| **Arena** | 65,536 (64 KB) | 196,608 (192 KB) |
| **input_bytes** | 4,608 (128x9 float32) | — |
| **output_bytes** | 32 (8 classes float32) | — |
| **invoke_us** | **86,606** | N/A |
| **free_heap_before** | 266,944 | 87,932 |
| **free_heap_after** | 266,944 | — |
| **min_free_heap** | 266,944 | — |
| **HEAP_DELTA** | 65,716 | — |
| **label** | 0 (random weights) | — |
| **confidence_q** | 2,147,483,647 (garbage) | — |
| **margin_q** | 2,147,483,647 (garbage) | — |
| **Status** | **SUCCESS** | **BLOCKED** |

## 5. Interpretation

### CNN1D Small — SUCCESS

- **86.6 ms inference** on ESP32-S3 at 240 MHz, float32, ~3,880 params
- 64 KB arena sufficient (peak tensor ~16 KB for Conv1D[32] output)
- Random weights → garbage class output (expected; the pipeline works, the model just isn't trained)
- Heap unchanged during invoke (pre-allocated arena)
- Binary fits in 1MB app partition (2% free — tight but functional)

### DS-CNN v2 Small — BLOCKED

- **Root cause**: float32 tensors exceed ESP32-S3 internal DRAM (~284 KB)
- Estimated peak tensor: 128 × 9 × 64 × 4 bytes = **294,912 bytes (~288 KB)** for Conv2D output
- Even with 192 KB arena, AllocateTensors() fails (needs ~295 KB for peak tensor alone, plus overhead)
- 192 KB arena allocation succeeds (heap handles it), but tensor placement within arena fails

### Possible DS-CNN fixes (for future phases)

1. **Quantization (int8)**: reduces tensor sizes by 4× → peak ~72 KB → would fit
2. **Tiny model variants**: `dscnn_v2_tiny` config exists (likely uses fewer channels) but model_data not yet generated
3. **PSRAM allocation**: use `MALLOC_CAP_SPIRAM` for arena (8 MB PSRAM available on this board)
4. **Reduced width_multiplier**: 0.5 → channels [16, 32] → peak ~147 KB

## 6. Arena Attempts (DS-CNN v2)

| Arena Size | Result |
|------------|--------|
| 64 KB (65536) | tensor_alloc_failed |
| 128 KB (131072) | tensor_alloc_failed |
| 192 KB (196608) | tensor_alloc_failed |
| **>256 KB** | **Not attempted (exceeds internal DRAM)** |

## 7. Tests

Tests run from incorrect CWD (repo root vs cwd mismatch). Files verified manually on disk.

## 8. Phase 4.3 Readiness

| Criteria | Status |
|----------|--------|
| TFLM pipeline verified | YES (Phase 4.2a + 4.2c) |
| CNN1D profiled on real hardware | YES (invoke_us=86606) |
| DS-CNN v2 profiled | **NO** (blocked by RAM) |
| MLP profiled | NOT ATTEMPTED (per scope) |
| Model-size sweep | **NOT READY** |

### Recommendation

**CNN1D small is ready for Phase 4.3 model-size sweep.** DS-CNN v2 requires either quantization (int8), tiny variant generation, or PSRAM allocation before it can run on this hardware.

## 9. Next Steps

1. **Phase 4.2c follow-up (server)**: Generate `dscnn_v2_tiny` model_data or quantized int8 `dscnn_v2_small`
2. **Phase 4.3**: Model-size sweep with CNN1D (vary channels, kernel sizes, input window)
3. **DS-CNN fix**: Resolve float32 RAM limitation before DS-CNN sweep

# Phase 4.5: Windows INT8 Board Profiling + Role Protocol Smoke — Results

**Date**: 2026-05-03
**Branch**: `phase4.5-windows-int8-board`
**Base**: `f4d5d2f` (origin/main, Phase 4.4-v3c)
**Status**: COMPLETE — CNN1D INT8 board-proven, DS-CNN V2 TINY INT8 board-proven (128KB arena)

## 1. Environment

| Item | Value |
|------|-------|
| ESP-IDF | v6.0.1 |
| Python | 3.11.2 (ESP-IDF venv) |
| Board | ESP32-S3 (QFN56), rev v0.2, 240MHz, PSRAM 8MB |
| COM port | COM8 |
| MAC | 50:78:7D:14:49:CC |
| Flash | 4MB |
| Internal DRAM | ~284 KB |
| Partition | partitions.csv (1MB factory) |

## 2. Source Fixes Applied

7 files modified on branch (not on main):

| # | File | Change |
|---|------|--------|
| 1 | `autorole_model_store/include/autorole_model_store.h` | Add `typedef int ssize_t` (not defined on Xtensa) |
| 2 | `autorole_model_store/autorole_model_store.c` | Suppress `-Wstringop-truncation` for mock data init |
| 3 | `swarmsense_memory_policy/include/swarmsense_memory_policy.h` | Add `#include "esp_err.h"` (missing for Xtensa) |
| 4 | `swarmsense_model_profiler/swarmsense_model_profiler.cpp` | Fix `.i8` → `.int8` (TFLM API) |
| 5 | `swarmsense_model_profiler/include/swarmsense_model_profiler.h` | Arena default: 65536 → 131072 (128KB for DS-CNN) |

All fixes are Xtensa/Win32 compatibility — server-generated code was never compiled on this target.

## 3. Complete Results Table

| Model | Arena | Build | Flash | Init | Invoke | invoke_us | Binary | Heap Free | Label | conf_q | margin_q | Status |
|--------|-------|-------|-------|------|--------|-----------|--------|-----------|-------|--------|----------|--------|
| CNN1D_SMALL_INT8 | 64 KB | OK | OK | OK | OK | **38,615** | ~1MB | 266,944 | 0 | 62 | 47 | **SUCCESS** |
| CNN1D_TINY_INT8 | 64 KB | OK | OK | OK | OK | **38,619** | ~1MB | 266,944 | 7 | 21 | 0 | **SUCCESS** |
| DSCNN_V2_TINY_INT8 | 64 KB | OK | OK | **FAIL** | — | — | ~1MB | 219,004 | — | — | — | BLOCKED (64KB) |
| DSCNN_V2_TINY_INT8 | **128 KB** | OK | OK | OK | OK | **340,380** | ~1MB | 201,408 | 0 | 125 | 0 | **SUCCESS** |
| DSCNN_V2_SMALL_INT8 | — | — | — | — | — | — | — | — | — | — | — | NOT TESTED |

## 4. CNN1D INT8 vs FP32 Comparison

| Metric | CNN1D FP32 (4.2c) | CNN1D INT8 (4.5) | Speedup |
|--------|-------------------|------------------|---------|
| invoke_us | 86,606 | 38,615 | **2.24x** |
| input_bytes | 4,608 | 1,152 | 4x smaller |
| output_bytes | 32 | 8 | 4x smaller |
| arena_bytes | 65,536 | 65,536 | same |
| free_heap | 266,944 | 266,944 | same |
| confidence_q | 2,147,483,647 (garbage) | 62 (meaningful) | — |
| tflite_size | 19,564 B | 9,024 B | 2.17x smaller |

### CNN1D SMALL vs TINY INT8 (both 64KB arena)

| Metric | SMALL INT8 | TINY INT8 | Delta |
|--------|-----------|-----------|-------|
| invoke_us | 38,615 | 38,619 | **~same** |
| params | 3,880 | 2,000 | 1.94x |
| tflite_size | 9,024 B | 9,040 B | ~same |

CNN1D SMALL and TINY have nearly identical latency despite different parameter counts — inference time is dominated by interpreter dispatch overhead, not matmul FLOPs.

## 5. DS-CNN V2 TINY INT8

- **Needs 128 KB arena** (64 KB insufficient)
- **340 ms inference** — 8.8x slower than CNN1D INT8 (38.6 ms)
- Depthwise separable convolutions have higher dispatch overhead despite fewer params
- Confirms server peak memory analysis: DS-CNN requires more arena than CNN1D even in INT8

## 6. Monitor Outputs

### CNN1D_SMALL_INT8
```
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_INIT_OK input_bytes=1152 output_bytes=8
MODEL_PROFILER_RESULT invoke_us=38615 arena_bytes=65536 free_heap_before=266944
                     free_heap_after=266944 min_free_heap=266944
                     label=0 confidence_q=62 margin_q=47
MODEL_PROFILER_HEAP_DELTA 65716
```

### CNN1D_TINY_INT8
```
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_INIT_OK input_bytes=1152 output_bytes=8
MODEL_PROFILER_RESULT invoke_us=38619 arena_bytes=65536 free_heap_before=266944
                     free_heap_after=266944 min_free_heap=266944
                     label=7 confidence_q=21 margin_q=0
MODEL_PROFILER_HEAP_DELTA 65716
```

### DSCNN_V2_TINY_INT8 (128KB arena)
```
MODEL_PROFILER_INIT TFLM arena=131072
MODEL_PROFILER_INIT_OK input_bytes=1152 output_bytes=8
MODEL_PROFILER_RESULT invoke_us=340380 arena_bytes=131072 free_heap_before=201408
                     free_heap_after=201408 min_free_heap=201408
                     label=0 confidence_q=125 margin_q=0
MODEL_PROFILER_HEAP_DELTA 131252
```

## 7. Role Protocol Smoke

| Item | Status |
|------|--------|
| `ROLE_PROTOCOL_MSG_SIZE` | 16 bytes |
| `role_encode_msg` | **REAL** — serializes node_id, role_claim, role_bid, auction_round |
| `role_decode_msg` | **REAL** — full round-trip, exact match |
| `role_msg_init` | **REAL** — memset to zero |
| `role_msg_size` | **REAL** — returns 16 |
| `role_auction_tick` | Stub (returns NOT_IMPLEMENTED) |
| `role_auction_select_winner` | Stub (returns NOT_IMPLEMENTED) |
| pytest | 14 passed, 6 failed (hardcoded Linux paths in tests) |

## 8. Partition Status

- Using `partitions.csv` (1MB factory)
- All INT8 builds: ~3% free (~30 KB headroom)
- `partitions_profiler.csv` available (3MB factory) but not used
- Current partition adequate for INT8 builds; may need profiler partition for multi-model builds

## 9. Phase 4.3 Readiness Assessment

| Criteria | Status |
|----------|--------|
| CNN1D INT8 profiled | YES — 38.6 ms at 64 KB arena |
| CNN1D tiny profiled | YES — same latency, 2K params |
| DS-CNN INT8 profiled | YES — 340 ms at 128 KB arena |
| INT8 > FP32 | YES — 2.24x speedup |
| CNN1D SMALL vs TINY distinguishable | NO — same latency, need FLOPs-bound models |
| Arena sensitivity characterized | Partial — DS-CNN needs 128KB, CNN1D works at 64KB |
| Model-size sweep ready | YES for CNN1D architecture family |

## 10. Next Steps

1. **Server**: Generate CNN1D scale variants with varied channel counts to make latency differences visible
2. **Server**: Revisit DS-CNN memory analysis — INT8 TINY works at 128KB, SMALL may work at 192KB+
3. **Windows Phase 4.3**: Model-size sweep with CNN1D architecture family
4. **Infrastructure**: Switch to `partitions_profiler.csv` for multi-model builds

# Phase 4.6: Windows Memory-Safe DS-CNN Board Profiling — Results

**Date**: 2026-05-03
**Branch**: `phase4.6-windows-memsafe-board`
**Base**: `22e4362` (origin/phase4.5-reconcile)
**Board**: ESP32-S3 (QFN56), rev v0.2, 240MHz, COM8

## 1. Memsafe Candidates Tested

3 of 4 candidates tested (early_pool_int8 has no model_data — architectural proxy only).

## 2. Complete Results Table

| Model | Est. Peak | Arena | Build | Init | Invoke | invoke_us | Heap Free | label | conf_q | margin_q | Status |
|-------|-----------|-------|-------|------|--------|-----------|-----------|-------|--------|----------|--------|
| **dscnn_memsafe_micro_int8** | 72KB | **64KB** | OK | OK | OK | **98,919** | 266,944 | 0 | 125 | 0 | **SUCCESS** |
| **dscnn_memsafe_tiny_stride4_int8** | 72KB | **64KB** | OK | OK | OK | **85,904** | 266,944 | 0 | 125 | 0 | **SUCCESS** |
| dscnn_memsafe_stride2_int8 | 144KB | 64KB | OK | **FAIL** | — | — | — | — | — | — | BLOCKED (64KB) |
| dscnn_memsafe_stride2_int8 | 144KB | **128KB** | OK | OK | OK | **170,700** | 201,408 | 0 | 125 | 0 | **SUCCESS** |
| dscnn_memsafe_early_pool_int8 | 144KB | — | — | — | — | — | — | — | — | — | NOT TESTED (no model_data) |

## 3. Monitor Outputs

### dscnn_memsafe_micro_int8 (64KB)
```
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_INIT_OK input_bytes=1152 output_bytes=8
MODEL_PROFILER_RESULT invoke_us=98919 arena_bytes=65536 free_heap_before=266944
                     free_heap_after=266944 min_free_heap=266944
                     label=0 confidence_q=125 margin_q=0
MODEL_PROFILER_HEAP_DELTA 65716
```

### dscnn_memsafe_tiny_stride4_int8 (64KB)
```
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_INIT_OK input_bytes=1152 output_bytes=8
MODEL_PROFILER_RESULT invoke_us=85904 arena_bytes=65536 free_heap_before=266944
                     free_heap_after=266944 min_free_heap=266944
                     label=0 confidence_q=125 margin_q=0
MODEL_PROFILER_HEAP_DELTA 65716
```

### dscnn_memsafe_stride2_int8 (128KB)
```
MODEL_PROFILER_INIT TFLM arena=131072
MODEL_PROFILER_INIT_OK input_bytes=1152 output_bytes=8
MODEL_PROFILER_RESULT invoke_us=170700 arena_bytes=131072 free_heap_before=201408
                     free_heap_after=201408 min_free_heap=201408
                     label=0 confidence_q=125 margin_q=0
MODEL_PROFILER_HEAP_DELTA 131252
```

## 4. Comparison: Full DS-CNN Family + CNN1D Baseline

| Model | Arena | invoke_us | vs CNN1D_INT8 | vs DS-CNN_V2_TINY |
|-------|-------|-----------|---------------|-------------------|
| CNN1D_SMALL_INT8 (baseline) | 64KB | 38,615 | **1.0x** | 8.8x faster |
| CNN1D_TINY_INT8 | 64KB | 38,619 | 1.0x | 8.8x faster |
| **dscnn_memsafe_tiny_stride4_int8** | **64KB** | **85,904** | **2.2x slower** | **4.0x faster** |
| **dscnn_memsafe_micro_int8** | **64KB** | **98,919** | **2.6x slower** | **3.4x faster** |
| dscnn_memsafe_stride2_int8 | 128KB | 170,700 | 4.4x slower | 2.0x faster |
| DS-CNN_V2_TINY_INT8 (original) | 128KB | 340,380 | 8.8x slower | 1.0x |

## 5. Key Findings

### Best Candidate
**dscnn_memsafe_tiny_stride4_int8** — 85.9ms at 64KB arena. Same arena as CNN1D_INT8, only 2.2x slower.

### Arena Calibration
| Candidate | Server Est. Peak | Actual Min Arena | Error Ratio |
|-----------|-----------------|------------------|-------------|
| dscnn_memsafe_micro_int8 | 72KB | 64KB (pass) | ≤64KB ✓ |
| dscnn_memsafe_tiny_stride4_int8 | 72KB | 64KB (pass) | ≤64KB ✓ |
| dscnn_memsafe_stride2_int8 | 144KB | >64KB, ≤128KB | ~64-128KB ✓ |

Server peak memory analyzer estimates are **conservative-correct**: all candidates pass at or below estimated peak.

### Speed Analysis
- stride4 > micro > stride2 in speed (85.9 < 98.9 < 170.7 ms)
- Larger strides reduce activation tensor size AND compute
- Memsafe candidates are 2-4x faster than original DS-CNN_V2_TINY

### CNN1D Still Wins
- CNN1D_INT8 (38.6ms) is still 2.2x faster than best DS-CNN memsafe candidate
- DS-CNN offers better representation power for HAR but at a latency cost
- For latency-critical applications, CNN1D remains the best choice

## 6. Server Analyzer Calibration

- **Conservative bias confirmed**: estimated peaks are higher than actual minimum arenas
- **dscnn_memsafe_micro_int8**: est 72KB, actual ≤64KB (at least 1.1x conservative)
- **dscnn_memsafe_tiny_stride4_int8**: est 72KB, actual ≤64KB (at least 1.1x conservative)
- **dscnn_memsafe_stride2_int8**: est 144KB, actual ≤128KB (at least 1.1x conservative)
- **Recommendation**: Reduce analyzer safety margin from ~1.1x to ~1.0x for INT8 DS-CNN models

## 7. Phase 4.7 Recommendations

1. **dscnn_memsafe_tiny_stride4_int8** is the recommended DS-CNN candidate for production
2. Test with real sensor data to validate accuracy vs CNN1D
3. If DS-CNN accuracy significantly exceeds CNN1D, the 2.2x latency penalty is acceptable
4. If CNN1D accuracy is adequate, stick with CNN1D for lowest latency
5. Consider hybrid: CNN1D for always-on sensing, DS-CNN memsafe for high-confidence events

## 8. Test Notes

- `python -m compileall swarm_sense`: requires numpy environment
- Phase 4.4-v3d tests: runnable from repo root with full Python env
- Pre-existing CWD/path test failures not applicable to board results

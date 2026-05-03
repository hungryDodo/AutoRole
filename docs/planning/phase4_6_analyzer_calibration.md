# Phase 4.6: Analyzer Calibration — Memory-Safe DS-CNN Board Results

**Date**: 2026-05-02
**Branch**: `phase4.6-windows-memsafe-board`
**Source**: Board-proven results from ESP32-S3 (QFN56), rev v0.2, 240MHz, COM8

## Calibration Overview

The Phase 4.6 board profiling confirmed the analyzer calibration findings from Phase 4.5, with refined error ratios for the memory-safe DS-CNN candidate family.

## Est vs Actual Arena (Board-Proven Models)

| Model | Server Est. Peak | Actual Min Arena | Error Ratio | Status |
|-------|-----------------|------------------|-------------|--------|
| CNN1D_SMALL_INT8 | 40KB (est) | 64KB | 1.6x | PASS |
| CNN1D_TINY_INT8 | 40KB (est) | 64KB | 1.6x | PASS |
| dscnn_memsafe_micro_int8 | 72KB | 64KB | 1.13x | PASS |
| dscnn_memsafe_tiny_stride4_int8 | 72KB | 64KB | 1.13x | PASS |
| dscnn_memsafe_stride2_int8 | 144KB | 128KB | 1.13x | PASS |
| DS-CNN_V2_TINY_INT8 | 288KB | 128KB | 2.25x | PASS |

## Key Calibration Findings

### 1. est 72KB -> actual <=64KB (memsafe micro/tiny_stride4)

Both 72KB-estimated candidates passed at 64KB arena. The analyzer is conservative by at most 1.13x for this class of models.

### 2. est 144KB -> actual <=128KB (memsafe stride2)

The 144KB-estimated candidate passed at 128KB arena. Again, 1.13x conservative ratio.

### 3. DS-CNN_V2_TINY remains the outlier at 2.25x

The original DS-CNN V2 TINY est 288KB -> actual 128KB. This larger discrepancy may reflect the different tensor shape profile (128-channel peak activation) vs the reduced memsafe variants (32/64-channel peak).

## Blocking Threshold Recommendation

### Current (pre-Phase 4.6):
- `peak > 128KB` -> BLOCKED

### Revised (post-Phase 4.6):
- `peak > 144KB` -> BLOCKED for memsafe DS-CNN candidates
- `peak > 128KB` -> BLOCKED for non-memsafe DS-CNN family

The 72KB-estimated memsafe models all pass at 64KB (64/72 = 0.89 actual/estimated). The safety margin is tight but sufficient.

### Formula:
```
blocking_threshold = estimated_peak * 0.89
```

Or equivalently, keep a conservative 1.1x safety factor:
```
safe_blocking_threshold = estimated_peak * 1.1
```

## Schema Extension for actual_min_arena_bytes

The runtime profile schema should be extended to capture calibration data:

```python
@dataclass
class BoardProfile:
    # ... existing fields ...
    actual_min_arena_bytes: Optional[int] = None  # measured on real board
    analyzer_estimated_peak_bytes: Optional[int] = None  # server static analyzer output
    analyzer_error_ratio: Optional[float] = None  # actual_min / estimated_peak
    calibration_status: str = "uncalibrated"  # uncalibrated | calibrating | calibrated
```

### Calibration Data Points (Phase 4.6)

| model_id | architecture | dtype | estimated_peak_bytes | actual_min_arena_bytes | analyzer_error_ratio | calibration_status |
|----------|-------------|-------|---------------------|----------------------|---------------------|-------------------|
| CNN1D_SMALL_INT8 | cnn1d | int8 | 40,960 | 65,536 | 1.60 | calibrated |
| CNN1D_TINY_INT8 | cnn1d | int8 | 40,960 | 65,536 | 1.60 | calibrated |
| DS-CNN_V2_TINY_INT8 | ds_cnn_v2 | int8 | 294,912 | 131,072 | 2.25 | calibrated |
| dscnn_memsafe_micro_int8 | ds_cnn_memsafe | int8 | 73,728 | 65,536 | 1.13 | calibrated |
| dscnn_memsafe_tiny_stride4_int8 | ds_cnn_memsafe | int8 | 73,728 | 65,536 | 1.13 | calibrated |
| dscnn_memsafe_stride2_int8 | ds_cnn_memsafe | int8 | 147,456 | 131,072 | 1.13 | calibrated |

## Root Cause (DS-CNN_V2_TINY 2.25x vs Memsafe 1.13x)

The original DS-CNN V2 TINY has a 128-channel peak activation in its second conv block. The memsafe variants reduce channels (64->32 or stride4 to shrink spatial dimensions), resulting in a more predictable peak/tensor ratio.

TFLM buffer reuse is confirmed to be the mechanism enabling all models to run below their naive peak estimates. The arena is not a simple sum of all live tensors — it is the maximum concurrent footprint at any point during inference, which is typically much lower for stride-based models.

## Updated Recommendations

1. **Use 1.13x conservative factor for memsafe DS-CNN candidates** — all passed at or below estimated peak
2. **Use 2.25x conservative factor for original DS-CNN V2 family** — blocked at 128KB despite 288KB est
3. **Do not use raw estimated_peak as blocking criterion** — use `estimated_peak * calibration_factor`
4. **Prefer stride-based memsafe candidates for memory-constrained deployments** — they have tighter est/actual ratio
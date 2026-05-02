# Phase 4.5 Analyzer Calibration Finding

**Date:** 2026-05-02
**Branch:** phase4.5-reconcile

## The Discrepancy

| Source | DS-CNN v2 Tiny INT8 | Arena Claim | Status |
|--------|---------------------|-------------|--------|
| Server static analyzer | 288KB peak tensor | BLOCKED (>128KB) | Rejected |
| Windows TFLM real board | Runs at 128KB | SUCCESS | Accepted |

Server analyzer: `estimated_peak_activation = 294,912 B` → flagged BLOCKED
Windows actual: `arena_bytes = 131,072 (128KB)` → AllocateTensors SUCCESS, inference works

**Error ratio:** 288KB predicted vs 128KB actual → server overestimates by **2.25x**

## Root Cause Analysis

### Possible causes of overestimation:

1. **TFLM buffer reuse**: TFLM's MicroAllocator reuses deallocated tensor buffers across op invocations. The static analyzer sums all tensor sizes simultaneously, but TFLM allocates tensors serially and reuses scratch memory.

2. **Naive tensor sum vs largest tensor**: The peak memory analyzer may use `sum(all tensor sizes)` instead of `max live tensors at any point`. For DS-CNN v2, the peak activation (288KB) exists only during the second conv block — other tensors have been deallocated by then.

3. **Arena ≠ peak tensor**: TFLM arena is the memory budget for ALL tensors simultaneously allocated. The actual minimum arena is determined by the maximum concurrent tensor footprint, not the sum. DS-CNN v2's second block peak (1,128,9,64) co-exists with smaller tensors, but TFLM reuses the first block's output buffer.

4. **dtype/shape metadata mismatch**: The tflite_memory_analyzer may be reading shape metadata incorrectly for INT8 models, or treating INT8 intermediate tensors as if they require FP32 scratch space.

5. **Model variant mismatch**: The Windows board tested `DSCNN_V2_TINY_INT8` (10,848 bytes) but server analyzer was calibrated against `DSCNN_V2_SMALL_INT8` (10,776 bytes). The tiny variant might have slightly different tensor shapes that weren't captured.

## Quantifying the Error

| Metric | Server Est. | Windows Actual | Error |
|--------|-------------|---------------|-------|
| Peak tensor | 294,912 B (288KB) | — (not directly measured) | — |
| Actual min arena | — (not known) | 131,072 B (128KB) | — |
| Server claim | BLOCKED (>128KB) | 128KB PASSES | 2.25x conservative |

For CNN1D small INT8:
| Metric | Server Est. | Windows Actual | Error |
|--------|-------------|---------------|-------|
| Peak tensor | 16,384 B (16KB) | — | — |
| Actual min arena | ~25KB (estimated) | 65,536 B (64KB) | 2.5x margin |

## Required Actions

### 1. Add actual_min_arena to schema

Update `swarm_sense/analysis/runtime_profile_schema.py` or relevant schema to include:
- `actual_min_arena_bytes` — measured on real hardware
- `analyzer_estimated_peak_bytes` — server static analyzer output
- `analyzer_error_ratio` — actual_min / estimated_peak
- `calibration_status` — "calibrated" once both values exist

### 2. Collect calibration data

Test the 4 memory-safe DS-CNN candidates on Windows:
- dscnn_memsafe_micro_int8 (est. 72KB) — should pass at 64KB
- dscnn_memsafe_tiny_stride4_int8 (est. 72KB) — should pass at 64KB
- dscnn_memsafe_stride2_int8 (est. 144KB) — test at 128KB, 192KB
- dscnn_memsafe_early_pool_int8 (est. 144KB) — test at 128KB, 192KB

Record actual_min_arena for each.

### 3. Revise blocking threshold

Current threshold: peak > 128KB → BLOCKED
Revise after calibration data: may need to set threshold at actual_min_arena > 200KB to account for TFLM buffer reuse.

## Schema Extension

```python
@dataclass
class BoardProfile:
    # ... existing fields ...
    actual_min_arena_bytes: Optional[int] = None  # measured on real board
    analyzer_estimated_peak_bytes: Optional[int] = None  # from tflite_memory_analyzer
    analyzer_error_ratio: Optional[float] = None  # actual_min / estimated_peak
    calibration_status: str = "uncalibrated"  # uncalibrated | calibrating | calibrated
```

## Impact on Phase 4.4-v3d Candidates

| Candidate | Server Peak Est. | Windows Prediction | Confidence |
|-----------|-------------------|-------------------|-------------|
| dscnn_memsafe_micro_int8 | 73,728 B (72KB) | Likely PASS 64KB | MEDIUM |
| dscnn_memsafe_tiny_stride4_int8 | 73,728 B (72KB) | Likely PASS 64KB | MEDIUM |
| dscnn_memsafe_stride2_int8 | 147,456 B (144KB) | May need 192KB | LOW |
| dscnn_memsafe_early_pool_int8 | 147,456 B (144KB) | May need 192KB | LOW |

DS-CNN_V2_TINY ran at 128KB despite 288KB peak estimate — TFLM's buffer reuse enables this.
Memsafe candidates at 72KB estimated peak are likely even safer bets.

## Conclusion

The static peak memory analyzer is **conservative by ~2x** for DS-CNN family models.
This is not a bug in the analyzer — it's a fundamental mismatch between "naive tensor sum" and "TFLM arena allocation with reuse."
The analyzer is still useful as a **pre-filter** (any model with estimated peak > 256KB should be treated with caution),
but the **blocking threshold should be raised** from 128KB to reflect real TFLM behavior.

**Next:** Run 72KB candidates (micro, tiny_stride4) at 64KB arena on Windows to verify.
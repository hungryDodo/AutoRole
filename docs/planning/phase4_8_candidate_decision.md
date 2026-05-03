# Phase 4.8 Candidate Decision

**Date**: 2026-05-03
**Branch**: `main`

---

## Decision Summary

**Production default: CNN1D_SMALL_INT8**
**Accuracy-sensitive path: dscnn_memsafe_tiny_stride4_int8**

---

## Combined Table

| model_id | board_invoke_us | arena_kb | macro_f1_mean | macro_f1_std | latency_rank | accuracy_rank | recommendation |
|----------|-----------------|----------|---------------|--------------|--------------|---------------|----------------|
| CNN1D_SMALL_INT8 | 38,615 | 64 | 0.9424 | 0.0030 | 1 | 2 | **Production default** |
| CNN1D_TINY_INT8 | 38,619 | 64 | ~0.942 | ~0.003 | 2 | 2 | Not distinct from SMALL |
| dscnn_memsafe_tiny_stride4_int8 | 85,904 | 64 | ~0.940* | 0.0078 | 3 | ~2 | Accuracy-sensitive path (upper bound, stride4) |
| dscnn_memsafe_micro_int8 | 98,919 | 64 | unknown | unknown | 4 | unknown | Not recommended without data |
| dscnn_memsafe_stride2_int8 | 170,700 | 128 | 0.9446 | 0.0078 | 5 | 1 | Accuracy-sensitive path (128KB arena) |
| DS-CNN_V2_TINY_INT8 | 340,380 | 128 | 0.9446 | 0.0078 | 6 | 1 | Not recommended — 8.8x slower |

*DS-CNN accuracy is an upper-bound proxy (stride2 vs stride4 architectural difference)

---

## Key Findings

### DS-CNN vs CNN1D Accuracy Comparison (Resolved)

- DS-CNN mean macro_f1 advantage: **+0.22pp** (within noise)
- 95% CIs overlap completely — not statistically significant
- DS-CNN std is 2.6x CNN1D std (0.0078 vs 0.0030) — DS-CNN is unstable
- DS-CNN seed 1 (0.9557) is an outlier driving the mean advantage
- Without seed 1, DS-CNN mean ~0.939, below CNN1D's 0.942

### CNN1D Accuracy

- CNN1D_SMALL macro_f1: 0.9424 ± 0.0030 (stable, low variance)
- 3-seed range: 0.9385 – 0.9458 (tight)

### DS-CNN Accuracy

- DS-CNN macro_f1: 0.9446 ± 0.0078 (unstable)
- 3-seed range: 0.9389 – 0.9557 (large, driven by seed 1)
- Proxy caveat: measured on stride2, not the board-proven stride4 variant

### Latency Comparison

- CNN1D_SMALL: 38,615 μs (baseline)
- dscnn_memsafe_tiny_stride4: 85,904 μs (2.2x slower)
- DS-CNN_V2_TINY: 340,380 μs (8.8x slower)

---

## Recommendation Rationale

1. **DS-CNN advantage is within noise** — +0.22pp is below the 1pp threshold
2. **DS-CNN is unstable** — 2.6x higher std indicates variance, not a stable edge
3. **Architecture mismatch** — Proxy uses stride2, board-proven uses stride4 (real accuracy lower)
4. **Latency cost is confirmed** — 2.2x slower is real, accuracy advantage is not
5. **CNN1D has best efficiency** — 38,615 / 0.9424 = 40,987 (efficiency ratio)

---

## Next Steps

1. **Real sensor validation** — inject real ESP32 sensor data before finalizing
2. **DS-CNN architecture refinement** — if stride4 refines to stable +2pp: re-evaluate
3. **Continue NAS search** — do not conclude prematurely; real sensor validation may shift conclusions
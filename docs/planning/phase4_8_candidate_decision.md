# Phase 4.8 Candidate Decision

**Date**: 2026-05-03
**Branch**: `main`

---

## Decision Summary

**Production default: CNN1D_SMALL_INT8**
**DS-CNN variants: NOT recommended — dominated on both latency AND accuracy**

---

## Combined Table

| model_id | board_invoke_us | arena_kb | macro_f1_mean | macro_f1_std | latency_rank | accuracy_rank | recommendation |
|----------|-----------------|----------|---------------|--------------|--------------|---------------|----------------|
| CNN1D_SMALL_INT8 | 38,615 | 64 | **0.9467** | 0.0091 | 1 | 1 | **Production default — wins both latency and accuracy** |
| CNN1D_TINY_INT8 | 38,619 | 64 | 0.7349 | 0.0165 | 2 | 4 | Not recommended — accuracy penalty too large |
| dscnn_memsafe_tiny_stride4_int8 | 85,904 | 64 | 0.9345 | 0.0044 | 3 | 2 | Not recommended — slower AND less accurate than CNN1D_SMALL |
| dscnn_memsafe_micro_int8 | 98,919 | 64 | 0.7851 | 0.0051 | 4 | 3 | Not recommended — large accuracy gap |
| dscnn_memsafe_stride2_int8 | 170,700 | 128 | 0.9446 | 0.0078 | 5 | 1 | Not recommended — 128KB arena, no accuracy advantage |
| DS-CNN_V2_TINY_INT8 | 340,380 | 128 | 0.9446 | 0.0078 | 6 | 1 | Not recommended — 8.8x slower, no accuracy advantage |

---

## Key Findings

### Phase 4.7b Proxy Reversal (CRITICAL)

Phase 4.7b reported DS-CNN (stride2 proxy) = 0.9446 vs CNN1D = 0.9424 — DS-CNN appeared ahead.
Phase 4.8 direct measurement with **correct board-proven architecture** reverses this:

| Model | Phase 4.7b (proxy/stride2) | Phase 4.8 (direct/stride4) | Winner |
|-------|--------------------------|---------------------------|--------|
| CNN1D_SMALL | 0.9424 | **0.9467** | Phase 4.8 |
| dscnn_memsafe_tiny_stride4 | 0.9446 (proxy) | **0.9345** (direct) | CNN1D takes lead |

**Conclusion**: CNN1D_SMALL wins on accuracy with correct architecture measurement.

### CNN1D Accuracy (Direct Measurement)

- CNN1D_SMALL macro_f1: **0.9467** ± 0.0091 (3-seed, correct CNN1DBaseline)
- CNN1D_TINY macro_f1: 0.7349 ± 0.0165 (not a viable production candidate)

### DS-CNN Accuracy (Direct Measurement, Correct Architecture)

- dscnn_memsafe_tiny_stride4 macro_f1: **0.9345** ± 0.0044 (stride4 at first DWConv — board-proven)
- dscnn_memsafe_micro macro_f1: 0.7851 ± 0.0051 (stride2 + reduced channels)
- DSCNNBaseline proxy: **NOT used** — stride2 at pool ≠ board-proven stride4 at DWConv

### Latency vs Accuracy Tradeoff

CNN1D_SMALL dominates on **both** dimensions simultaneously:
- **Latency**: 38,615μs (2.2x faster than best DS-CNN)
- **Accuracy**: 0.9467 (1.22pp above dscnn_memsafe_tiny_stride4)

No DS-CNN variant is viable within 64KB constraint.

---

## Recommendation Rationale

1. **CNN1D_SMALL wins on BOTH latency and accuracy** — first time both dimensions align
2. **DS-CNN is dominated**: 85,904μs AND 1.22pp below CNN1D — no winning regime
3. **Architecture correctness confirmed**: dscnn_memsafe_tiny_stride4 measured with stride4 (board-proven), not stride2 proxy
4. **CNN1D_TINY eliminated**: 0.7349 macro_f1 is too low despite same latency as CNN1D_SMALL
5. **dscnn_memsafe_micro eliminated**: 0.7851 macro_f1 — channel reduction has high accuracy cost

---

## Next Steps

1. **Real sensor validation** — inject real ESP32 sensor data to confirm CNN1D_SMALL holds
2. **CNN1D production hardening** — focus on communication integration, real-time pipeline
3. **Do NOT pursue DS-CNN** — no variant wins on either latency or accuracy within 64KB
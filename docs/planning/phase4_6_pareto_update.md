# Phase 4.6: Pareto Frontier Update — Board-Proven Model Latency vs Arena

**Date**: 2026-05-03
**Branch**: `nightly/phase4.7-autonomy`
**Based on**: Phase 4.5 (CNN1D INT8) + Phase 4.6 (memsafe DS-CNN) board results

## 1. Board-Proven Results Summary

All six candidates below are **board-proven** on ESP32-S3 (QFN56, 240MHz, PSRAM 8MB).

| Model | Arena | invoke_us | Relative Speed | Status |
|-------|-------|-----------|---------------|--------|
| CNN1D_SMALL_INT8 | 64 KB | 38,615 | **1.0x (baseline)** | SUCCESS |
| CNN1D_TINY_INT8 | 64 KB | 38,619 | 1.0x | SUCCESS |
| dscnn_memsafe_tiny_stride4_int8 | 64 KB | 85,904 | 2.22x slower | SUCCESS |
| dscnn_memsafe_micro_int8 | 64 KB | 98,919 | 2.56x slower | SUCCESS |
| dscnn_memsafe_stride2_int8 | 128 KB | 170,700 | 4.42x slower | SUCCESS |
| DS-CNN_V2_TINY_INT8 | 128 KB | 340,380 | 8.81x slower | SUCCESS |

## 2. Speed Ranking vs CNN1D_SMALL_INT8 Baseline

| Rank | Model | invoke_us | Slowdown Factor |
|------|-------|-----------|-----------------|
| 1 | CNN1D_SMALL_INT8 | 38,615 | 1.00x |
| 1 | CNN1D_TINY_INT8 | 38,619 | 1.00x |
| 3 | dscnn_memsafe_tiny_stride4_int8 | 85,904 | 2.22x |
| 4 | dscnn_memsafe_micro_int8 | 98,919 | 2.56x |
| 5 | dscnn_memsafe_stride2_int8 | 170,700 | 4.42x |
| 6 | DS-CNN_V2_TINY_INT8 | 340,380 | 8.81x |

**Note**: CNN1D_SMALL and CNN1D_TINY are effectively tied (~same latency, ~same arena, ~same tflite size). SMALL has 3,880 params vs TINY's 2,000, but inference time is dominated by interpreter dispatch overhead, not matmul FLOPs.

## 3. Pareto Frontier Analysis

A candidate is **Pareto-optimal** if no other candidate is better in both latency AND arena. A candidate is **dominated** if another candidate exists that is strictly better in both dimensions.

### Pareto Frontier Table

| Model | Arena | invoke_us | Pareto-Optimal? |
|-------|-------|-----------|-----------------|
| **CNN1D_SMALL_INT8** | 64 KB | 38,615 | **YES** — fastest, smallest arena |
| **CNN1D_TINY_INT8** | 64 KB | 38,619 | **YES** — tied fastest, tied smallest arena |
| **dscnn_memsafe_tiny_stride4_int8** | 64 KB | 85,904 | **YES** — next fastest, same arena as CNN1D |
| dscnn_memsafe_micro_int8 | 64 KB | 98,919 | DOMINATED — slower than stride4, same arena |
| dscnn_memsafe_stride2_int8 | 128 KB | 170,700 | CONDITIONAL — only Pareto at 128KB |
| DS-CNN_V2_TINY_INT8 | 128 KB | 340,380 | DOMINATED — worse than stride2 in both dimensions |

### Dominance Reasoning

- **dscnn_memsafe_micro_int8** (98.9ms, 64KB): dominated by dscnn_memsafe_tiny_stride4_int8 (85.9ms, 64KB) — same arena, slower.
- **DS-CNN_V2_TINY_INT8** (340ms, 128KB): dominated by dscnn_memsafe_stride2_int8 (170ms, 128KB) — same arena, 2x slower.
- **dscnn_memsafe_stride2_int8** at 64KB is blocked (init fail); at 128KB it is Pareto among 128KB models but note it is slower than all 64KB Pareto models.

### Pareto-Optimal Set

| Model | invoke_us | Arena | Justification |
|-------|-----------|-------|---------------|
| CNN1D_SMALL_INT8 | 38,615 | 64 KB | Fastest overall; no tradeoff needed |
| CNN1D_TINY_INT8 | 38,619 | 64 KB | Tied fastest; fewer params (2K vs 3.8K) |
| dscnn_memsafe_tiny_stride4_int8 | 85,904 | 64 KB | Best DS-CNN candidate; same arena as CNN1D, 2.2x slower |

These three form the **Pareto frontier**: any candidate added must accept a tradeoff in at least one dimension.

## 4. Key Observations

1. **CNN1D_SMALL_INT8 and CNN1D_TINY_INT8 are functionally equivalent** on latency and arena. Use SMALL for slightly more capacity or TINY for fewer params — latency difference is noise.

2. **dscnn_memsafe_tiny_stride4_int8 is the best DS-CNN candidate**: same 64KB arena as CNN1D, only 2.22x slower, significantly faster than any other DS-CNN variant.

3. **DS-CNN_V2_TINY_INT8 is dominated** by the memsafe stride2 variant at the same 128KB arena (170ms vs 340ms). Not a competitive candidate.

4. **dscnn_memsafe_stride2_int8 requires 128KB** but is still 2x faster than DS-CNN_V2_TINY at the same arena. If 128KB is acceptable, this is a better DS-CNN choice than DS-CNN_V2_TINY.

## 5. Validation Status Summary

| Candidate | Board Latency Proven | Accuracy on PAMAP2/MHEALTH | Energy Measured | Real Sensor Tested |
|-----------|---------------------|----------------------------|-----------------|-------------------|
| CNN1D_SMALL_INT8 | YES (38.6ms) | **UNKNOWN — pending** | NO | NO |
| CNN1D_TINY_INT8 | YES (38.6ms) | **UNKNOWN — pending** | NO | NO |
| dscnn_memsafe_tiny_stride4_int8 | YES (85.9ms) | **UNKNOWN — pending** | NO | NO |
| dscnn_memsafe_stride2_int8 | YES (170ms @ 128KB) | **UNKNOWN — pending** | NO | NO |
| DS-CNN_V2_TINY_INT8 | YES (340ms @ 128KB) | **UNKNOWN — pending** | NO | NO |

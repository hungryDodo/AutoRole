# Phase 4.6: Pareto Frontier Update — Board-Proven Model Latency vs Arena

**Date**: 2026-05-03
**Branch**: `nightly/phase4.7-autonomy`
**Based on**: Phase 4.5 (CNN1D INT8) + Phase 4.6 (memsafe DS-CNN) board results

## 1. Board-Proven Results Summary

All six candidates below are **board-proven** on ESP32-S3 (QFN56, 240MHz, PSRAM 8MB).

| Model | Arena | invoke_us | Relative Speed | macro_f1 | accuracy | Params | Status |
|-------|-------|-----------|---------------|----------|----------|--------|--------|
| CNN1D_SMALL_INT8 | 64 KB | 38,615 | **1.0x (baseline)** | 0.7563 | 0.8497 | 3,880 | SUCCESS |
| CNN1D_TINY_INT8 | 64 KB | 38,619 | 1.0x | UNK | UNK | 2,000 | SUCCESS |
| dscnn_memsafe_tiny_stride4_int8 | 64 KB | 85,904 | 2.22x slower | **0.9167** | **0.9216** | 12,826 | SUCCESS |
| dscnn_memsafe_micro_int8 | 64 KB | 98,919 | 2.56x slower | UNK | UNK | ~9,000 | SUCCESS |
| dscnn_memsafe_stride2_int8 | 128 KB | 170,700 | 4.42x slower | UNK | UNK | ~21,000 | SUCCESS |
| DS-CNN_V2_TINY_INT8 | 128 KB | 340,380 | 8.81x slower | UNK | UNK | ~40,000 | SUCCESS |

*macro_f1 and accuracy from Phase 4.7 accuracy pilot on PAMAP2 (window_random, zscore, limit_train=1024, seed=1, epochs=5). CNN1D numbers are from the cnn1d run; DS-CNN numbers from the dscnn run.*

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

| Model | Arena | invoke_us | macro_f1 | accuracy | Pareto-Optimal? |
|-------|-------|-----------|----------|----------|-----------------|
| **CNN1D_SMALL_INT8** | 64 KB | 38,615 | 0.7563 | 0.8497 | **YES** — fastest, smallest arena; lower accuracy (+16pp macro_f1 gap vs DS-CNN) |
| **CNN1D_TINY_INT8** | 64 KB | 38,619 | UNK | UNK | **YES** — tied fastest, tied smallest arena (accuracy unknown) |
| **dscnn_memsafe_tiny_stride4_int8** | 64 KB | 85,904 | **0.9167** | **0.9216** | **YES** — +16pp macro_f1 over CNN1D, same arena, 2.2x slower latency |
| dscnn_memsafe_micro_int8 | 64 KB | 98,919 | UNK | UNK | DOMINATED — slower than stride4, same arena |
| dscnn_memsafe_stride2_int8 | 128 KB | 170,700 | UNK | UNK | CONDITIONAL — only Pareto at 128KB; accuracy unknown |
| DS-CNN_V2_TINY_INT8 | 128 KB | 340,380 | UNK | UNK | DOMINATED — worse than stride2 in both dimensions |

### Accuracy-Augmented Dominance Reasoning

When both latency AND accuracy are considered, the Pareto frontier shifts:
- **CNN1D dominates on latency** (38.6ms vs 85.9ms), but **DS-CNN dominates on accuracy** (+16.04 pp macro_f1, +7.19 pp accuracy).
- These are **orthogonal tradeoffs**: CNN1D is faster, DS-CNN is more accurate. Both are Pareto-optimal at their respective extremes.
- The 2.22x latency penalty for DS-CNN may be acceptable given the substantial accuracy gain for accuracy-sensitive applications.

- **dscnn_memsafe_micro_int8** (98.9ms, 64KB): dominated by dscnn_memsafe_tiny_stride4_int8 (85.9ms, 64KB) — same arena, slower.
- **DS-CNN_V2_TINY_INT8** (340ms, 128KB): dominated by dscnn_memsafe_stride2_int8 (170ms, 128KB) — same arena, 2x slower.
- **dscnn_memsafe_stride2_int8** at 64KB is blocked (init fail); at 128KB it is Pareto among 128KB models but note it is slower than all 64KB Pareto models.

### Pareto-Optimal Set (Latency + Accuracy)

| Model | invoke_us | Arena | macro_f1 | accuracy | Justification |
|-------|-----------|-------|----------|----------|---------------|
| CNN1D_SMALL_INT8 | 38,615 | 64 KB | 0.7563 | 0.8497 | Fastest overall; lower accuracy — use for latency-sensitive paths |
| dscnn_memsafe_tiny_stride4_int8 | 85,904 | 64 KB | **0.9167** | **0.9216** | +16.04 pp macro_f1 over CNN1D; same 64KB arena; 2.2x slower — use for accuracy-sensitive paths |

These two form the **accuracy-aware Pareto frontier**: CNN1D for speed, DS-CNN for accuracy. The 2.22x latency penalty is the cost of the +16pp macro_f1 gain.

**CNN1D_TINY_INT8** is omitted from the final frontier since its accuracy is unknown; it is latency-identical to CNN1D_SMALL and would occupy the same point on the latency frontier if accuracy matches.

## 4. Key Observations

1. **CNN1D_SMALL_INT8 and CNN1D_TINY_INT8 are functionally equivalent** on latency and arena. Use SMALL for slightly more capacity or TINY for fewer params — latency difference is noise.

2. **dscnn_memsafe_tiny_stride4_int8 is the best DS-CNN candidate**: same 64KB arena as CNN1D, only 2.22x slower, significantly faster than any other DS-CNN variant.

3. **DS-CNN_V2_TINY_INT8 is dominated** by the memsafe stride2 variant at the same 128KB arena (170ms vs 340ms). Not a competitive candidate.

4. **dscnn_memsafe_stride2_int8 requires 128KB** but is still 2x faster than DS-CNN_V2_TINY at the same arena. If 128KB is acceptable, this is a better DS-CNN choice than DS-CNN_V2_TINY.

## 5. Validation Status Summary

| Candidate | Board Latency Proven | PAMAP2 macro_f1 | PAMAP2 accuracy | Energy Measured | Real Sensor Tested |
|-----------|---------------------|-----------------|-----------------|-----------------|-------------------|
| CNN1D_SMALL_INT8 | YES (38.6ms) | **0.7563** (pilot) | **0.8497** (pilot) | NO | NO |
| CNN1D_TINY_INT8 | YES (38.6ms) | UNK | UNK | NO | NO |
| dscnn_memsafe_tiny_stride4_int8 | YES (85.9ms) | **0.9167** (pilot) | **0.9216** (pilot) | NO | NO |
| dscnn_memsafe_stride2_int8 | YES (170ms @ 128KB) | UNK | UNK | NO | NO |
| DS-CNN_V2_TINY_INT8 | YES (340ms @ 128KB) | UNK | UNK | NO | NO |

*Pilot = Phase 4.7 accuracy pilot (limit_train=1024, seed=1, epochs=5, PAMAP2 window_random). Full accuracy validation pending.*

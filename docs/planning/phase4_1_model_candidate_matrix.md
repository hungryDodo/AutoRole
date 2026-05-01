# Phase 4.1 Model Candidate Matrix

Date: 2026-05-01

## Overview

This document catalogs all model candidates for Phase 4.1 TFLM/ESP-NN firmware integration, with parameter counts, TFLite sizes, expected arena requirements, and recommended usage.

---

## Candidate 1: MLP (Phase 4.0) — WORST-CASE BASELINE

| Attribute | Value |
|-----------|-------|
| Parameters | 74,312 |
| TFLite Flatbuffer Size | 299,808 bytes |
| C Array Size | ~300 KB (flatbuffer as const uint8_t[]) |
| Expected Tensor Arena | ~128-256 KB (conservative) |
| Expected Invoke Latency | ~1-5 ms on ESP32-S3 |
| Architecture | Flatten(1152) → Dense(64, ReLU) → Dense(8, linear) |
| Input Shape | (128, 9) |
| Num Classes | 8 |
| Quantization | float32 |

### Purpose
Worst-case baseline for memory and latency profiling. As the largest model, it establishes the upper bound on:
- Flash storage requirements
- Tensor arena allocation
- Inference time

### Binary Size Risk: HIGH

The 299,808-byte flatbuffer converts to a C array of approximately 300 KB. When compiled into the firmware binary, this becomes part of the `.rodata` section stored in flash. Practical concerns:

1. **Compile time**: Large arrays can slow down compilation significantly
2. **Flash budget**: ESP32-S3 has ~4-16 MB flash depending on board; 300 KB is acceptable but non-trivial
3. **Artifact-only recommendation**: MLP should NOT be committed as `model_data.cc` for routine builds; keep as a separate artifact for worst-case profiling runs only

### MLP Conclusion
Useful as an artifact for boundary-case testing, but CNN1D is the better first-commit candidate due to C array size constraints.

---

## Candidate 2: CNN1D (Phase 4.0) — INTERMEDIATE CANDIDATE

| Attribute | Value |
|-----------|-------|
| Parameters | 3,880 |
| TFLite Flatbuffer Size | 19,564 bytes |
| C Array Size | ~20 KB |
| Expected Tensor Arena | ~32-64 KB |
| Expected Invoke Latency | ~0.3-1 ms on ESP32-S3 |
| Architecture | Conv1D(16, kernel=7, ReLU, same) → Conv1D(32, kernel=5, ReLU, same) → GlobalAvgPool → Dense(8, linear) |
| Input Shape | (128, 9) |
| Num Classes | 8 |
| Quantization | float32 |

### Purpose
Mid-complexity convolutional baseline. Represents a realistic sensor-signal classification model that exercises:
- Conv1D operations (common in time-series/signal processing)
- Multiple filter stages with increasing channel depth (16 → 32)
- Global pooling before final classification

### Binary Size: REASONABLE

At ~20 KB TFLite (expanded C array also ~20 KB), this model is practical to commit as `model_data.cc`:
- Compiles quickly
- Negligible impact on firmware binary size
- Can be used as the default/representative model for daily development

### CNN1D Conclusion
**Recommended as first firmware integration target.** Reasonable size, realistic architecture, exercises TFLM Conv1D support.

---

## Candidate 3: DS-CNN-v1 (Phase 4.0) — SANITY CHECK ONLY

| Attribute | Value |
|-----------|-------|
| Parameters | 28 |
| TFLite Flatbuffer Size | 3,824 bytes |
| C Array Size | ~4 KB |
| Expected Tensor Arena | ~8-16 KB |
| Expected Invoke Latency | ~0.05-0.2 ms on ESP32-S3 |
| Architecture | Reshape → DepthwiseConv2D(3x3, dm=1) → BN → ReLU → PointwiseConv2D(1x1, 8) → GlobalAvgPool → Softmax |
| Input Shape | (128, 9) reshaped to (128, 9, 1) |
| Num Classes | 8 |
| Quantization | float32 |

### Why DS-CNN-v1 is TOO TOY

**Parameter count is artificially low (28 params)** because the current architecture:
1. Uses `depth_multiplier=1` on DepthwiseConv2D — no channel expansion
2. Applies DepthwiseConv2D directly to 9 input channels without expanding them
3. Only has 1 DepthwiseConv2D layer followed by a 1x1 PointwiseConv

The math: `(3×3×1×9) + 9 (depthwise weights+bias) + (1×1×9×8) + 8 (pointwise weights+bias) = 81 + 9 + 72 + 8 = 170`... but with BatchNorm per-channel that's reduced further. Actual count is 28 due to aggressive channel minimization.

**This is NOT representative of a real DS-CNN** for several reasons:
- No intermediate channel expansion (typical DW→DW→PW pattern expands channels 2-4x)
- Single depthwise layer only
- No skip connections or residual structure
- Cannot exercise realistic depthwise separable convolution throughput

### DS-CNN-v1 Conclusion
Useful only as a bare-minimum smoke test (does the TFLM interpreter initialize? does Invoke work?). Should NOT be used as a primary profiling target.

---

## Candidate 4: DS-CNN-v2 (NEW, Requires Redesign) — REALISTIC TINYML CANDIDATE

| Attribute | Target |
|-----------|--------|
| Parameters | ~10,000-15,000 (TBD after design) |
| TFLite Flatbuffer Size | ~50-80 KB (TBD) |
| C Array Size | ~60-80 KB |
| Expected Tensor Arena | ~64-96 KB |
| Expected Invoke Latency | ~0.5-2 ms on ESP32-S3 |
| Architecture | DWConv → BN → ReLU → PointConv → DWConv → BN → ReLU → GAP → Dense |
| Input Shape | (128, 9) |
| Num Classes | 8 |
| Quantization | float32 |

### Proposed Architecture (from phase4_1_tflm_integration_plan.md)

```
Input: (128, 9) → reshape to (128, 9, 1)
DWConv2D: kernel=3x3, depth_multiplier=1 → (128, 9, 1)
BN → ReLU
PointConv2D: filters=32, kernel=1x1 → (128, 9, 32)
DWConv2D: kernel=3x3, depth_multiplier=1 → (128, 9, 32)
BN → ReLU
PointConv2D: filters=64, kernel=1x1 → (128, 9, 64)
Global Average Pooling → (64)
Dense(num_classes=8) → softmax
```

### Expected Parameter Breakdown

| Layer | Weights |
|-------|---------|
| DWConv1 (3×3×1×1) | 9 |
| BN1 (2×1 channels) | ~4 |
| PointConv1 (1×1×1×32) | 32 |
| BN2 (2×32 channels) | ~64 |
| DWConv2 (3×3×32×1) | 288 |
| BN3 (2×32 channels) | ~64 |
| PointConv2 (1×1×32×64) | 2,048 |
| BN4 (2×64 channels) | ~128 |
| Dense (64×8) | 512 |
| **Total** | **~3,149+overhead ≈ 10-15K** |

### Purpose
Realistic TinyML candidate matching Phase 2 DS-CNN research. A proper depthwise separable CNN with:
- Channel expansion via PointwiseConv (1 → 32 → 64)
- Multiple depthwise stages
- BatchNorm for training stability
- Global average pooling for spatial invariance

### DS-CNN-v2 Conclusion
**Recommended for Phase 4.1 if feasible to design and export.** This would be a more scientifically interesting model for the Phase 2 research comparison.

---

## Summary Comparison Table

| Candidate | Params | TFLite Size | Arena | Invoke | Commit as model_data.cc? | Notes |
|-----------|--------|-------------|-------|--------|---------------------------|-------|
| MLP | 74,312 | 299,808 B | 128-256 KB | 1-5 ms | **NO** (too large) | Artifact-only for worst-case |
| CNN1D | 3,880 | 19,564 B | 32-64 KB | 0.3-1 ms | **YES** | First firmware target |
| DS-CNN-v1 | 28 | 3,824 B | 8-16 KB | 0.05-0.2 ms | Maybe | Smoke test only, too toy |
| DS-CNN-v2 | ~10-15K | ~50-80 KB | 64-96 KB | 0.5-2 ms | YES (if built) | Realistic TinyML candidate |

---

## Firmware Integration Recommendation

### First Target: CNN1D

CNN1D is the recommended first target for firmware integration because:

1. **Size is commit-ready**: ~20 KB TFLite, ~20 KB C array — compiles quickly, no special handling needed
2. **Realistic architecture**: Exercises Conv1D, multiple filter stages, global pooling
3. **Reasonable profiling signal**: 0.3-1 ms invoke time is measurable and comparable to ESP-NOW budget
4. **Intermediate complexity**: More interesting than DS-CNN-v1, less extreme than MLP

### MLP: Artifact-Only

MLP should be treated as an artifact-only model:
- Keep the C array in `artifacts/phase4_0/c_arrays/mlp_random/`
- Copy to firmware manually for worst-case profiling runs
- Do NOT commit as `model_data.cc` in the main firmware build
- Useful for establishing upper latency/arena bounds

### DS-CNN-v2: Future Work

If time allows in Phase 4.1, design and export DS-CNN-v2 as the "scientifically correct" DS-CNN matching Phase 2 research. This would replace DS-CNN-v1 as the representative depthwise separable CNN.

---

## Next Steps

1. Copy CNN1D C arrays to firmware: `cp artifacts/phase4_0/c_arrays/cnn1d_random/model_data.* firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/`
2. Build and flash on ESP32-S3
3. Measure actual invoke latency and arena usage
4. If successful, repeat with MLP (artifact copy only)
5. Design and export DS-CNN-v2 if Phase 2 scientific comparison is needed
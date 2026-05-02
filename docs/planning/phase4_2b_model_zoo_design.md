# Phase 4.2b Model Zoo Design

Date: 2026-05-01

## Overview

This document describes the design rationale for the Phase 4.2 model zoo — a set of six scale variants spanning three architectures (DS-CNN v2, CNN1D, MLP) across two size tiers each (tiny, small). All models share fixed input shape `[128, 9]` and 8 output classes for consistent comparison on ESP32-S3.

---

## Size Targets

| Tier | TFLite Size | Parameter Count | Intended Use |
|------|-------------|-----------------|--------------|
| **tiny** | <10 KB | <5K | Smoke-test / sanity checks on target |
| **small** | 10–50 KB | 5K–20K | Primary board profiling targets |
| medium (optional) | 50–200 KB | 20K–80K | Extended sweep / research comparison |

---

## DS-CNN v2 Architecture

Base architecture (from `model_defs.py::build_dscnn_v2`):

```
Input (128, 9) → Reshape → (128, 9, 1)
Block 1: DWConv2D(3x3, dm=1) → BN → ReLU → PointConv2D(C1, 1x1) → BN → ReLU
Block 2: DWConv2D(3x3, dm=1) → BN → ReLU → PointConv2D(C2, 1x1) → BN → ReLU
GlobalAveragePooling2D → Dense(8) → Softmax
```

### dscnn_v2_tiny

| Config Key | Value |
|------------|-------|
| `width_multiplier` | 0.25 |
| `point_conv_channels` | [8, 16] |
| Expected params | ~1K |
| Expected tflite | <10 KB |
| `intended_use` | sanity |
| `expected_profile_phase` | 4.2c |

**Rationale**: Uses 4x channel reduction from small variant. Smoke-test to verify TFLM interpreter, memory allocation, and invoke cycle work correctly. Too small for meaningful accuracy comparison but useful as absolute baseline.

### dscnn_v2_small

| Config Key | Value |
|------------|-------|
| `width_multiplier` | 1.0 |
| `point_conv_channels` | [32, 64] |
| Expected params | ~10–15K |
| Expected tflite | ~50–80 KB |
| `intended_use` | board_profile |
| `expected_profile_phase` | 4.3 |

**Rationale**: Full two-block DS-CNN v2 as described in `phase4_1_model_candidate_matrix.md`. Primary profiling target for Phase 4.3 to establish realistic latency/arena for a proper depthwise separable CNN matching Phase 2 research.

---

## CNN1D Architecture

Base architecture (from `model_defs.py::build_cnn1d`):

```
Input (128, 9)
Conv1D(F1, kernel=K1, ReLU, same) → Conv1D(F2, kernel=K2, ReLU, same) → GlobalAveragePooling1D → Dense(8)
```

### cnn1d_tiny

| Config Key | Value |
|------------|-------|
| `channels` | [8, 16] |
| `kernel_sizes` | [5, 3] |
| Expected params | ~0.9K |
| Expected tflite | ~5 KB |
| `intended_use` | sanity |
| `expected_profile_phase` | 4.2c |

**Rationale**: Minimal Conv1D stack — 8 then 16 filters. Small kernels (5, 3) reduce compute load further. Serves as sanity-check counterpart to dscnn_v2_tiny, testing Conv1D operation specifically versus depthwise separable convolutions.

### cnn1d_small

| Config Key | Value |
|------------|-------|
| `channels` | [16, 32] |
| `kernel_sizes` | [7, 5] |
| Expected params | ~3.9K |
| Expected tflite | ~20 KB |
| `intended_use` | board_profile |
| `expected_profile_phase` | 4.3 |

**Rationale**: Matches the CNN1D described in `phase4_1_model_candidate_matrix.md`. This was already identified as the recommended first firmware target. Primary board profiling alongside dscnn_v2_small. At ~20 KB C array size it is commit-ready as `model_data.cc`.

---

## MLP Architecture

Base architecture (from `model_defs.py::build_mlp`):

```
Input (128, 9) → Flatten → Dense(H, ReLU) → Dense(8)
```

Where `H` is `hidden_units`.

### mlp_tiny

| Config Key | Value |
|------------|-------|
| `hidden_units` | 16 |
| Expected params | ~18.5K |
| Expected tflite | ~75 KB |
| `intended_use` | sanity |
| `expected_profile_phase` | 4.2c |

**Rationale**: Despite being called "tiny," this model is still ~75 KB due to the large input dimension (128×9=1152). The 16-unit hidden layer produces an MLP with 18.5K params — smaller than the 74K `mlp_small` but still larger than any convolutional model. Useful as a middle-ground sanity test that exercises fully-connected inference paths.

### mlp_small

| Config Key | Value |
|------------|-------|
| `hidden_units` | 64 |
| Expected params | ~74K |
| Expected tflite | ~300 KB |
| `intended_use` | sweep |
| `expected_profile_phase` | 4.4 |

**Rationale**: Worst-case baseline as described in `phase4_1_model_candidate_matrix.md`. Artifact-only for Phase 4.4 profiling runs. Do NOT commit as `model_data.cc` for routine builds. Establishes upper bounds on arena and latency among the model zoo.

---

## Summary Matrix

| Config File | Architecture | Params | TFLite Size | Tier | Intended Use |
|-------------|--------------|--------|-------------|------|--------------|
| `dscnn_v2_tiny.yaml` | ds_cnn_v2 | ~1K | <10 KB | tiny | sanity |
| `dscnn_v2_small.yaml` | ds_cnn_v2 | ~10–15K | 50–80 KB | small | board_profile |
| `cnn1d_tiny.yaml` | cnn1d | ~0.9K | ~5 KB | tiny | sanity |
| `cnn1d_small.yaml` | cnn1d | ~3.9K | ~20 KB | small | board_profile |
| `mlp_tiny.yaml` | mlp | ~18.5K | ~75 KB | tiny | sanity |
| `mlp_small.yaml` | mlp | ~74K | ~300 KB | small | sweep |

---

## Profiling Order Recommendation

1. **Phase 4.2c** — Sanity checks (all six tiny variants): verify TFLM init, memory allocation, and end-to-end invoke works on ESP32-S3
2. **Phase 4.3** — Board profiling of small variants: cnn1d_small + dscnn_v2_small as primary targets
3. **Phase 4.4** — Full sweep including mlp_small for worst-case bounds

---

## Config Implementation Notes

- `model_defs.py::build_from_config()` maps `architecture` strings (`ds_cnn_v2`, `cnn1d`, `mlp`) to model builders
- DS-CNN v2 configs use `width_multiplier` and explicit `point_conv_channels` keys that must be read by the export script and passed into the builder
- CNN1D configs use `channels` and `kernel_sizes` lists
- MLP configs use `hidden_units` scalar
- All configs use `input_shape: [128, 9]`, `num_classes: 8`, `quantization: none` (float32)
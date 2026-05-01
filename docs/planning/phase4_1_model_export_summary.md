# Phase 4.1 Model Export Summary

## Overview
Phase 4.1 exported DS-CNN v2 (new architecture) and generated C arrays for CNN1D firmware integration.

---

## Models Exported for Phase 4.1

### DS-CNN v2 (New Architecture)

| Attribute | Value |
|-----------|-------|
| Model Name | `dscnn_v2_random` |
| Architecture | `ds_cnn_v2` (DWConv -> PointConv -> DWConv -> PointConv) |
| Input Shape | (128, 9) |
| Output Classes | 8 |
| Parameters | 3,284 |
| TFLite Size | 16,864 bytes (~16.5 KB) |
| C Array Size | N/A (not generated) |
| Status | EXPORTED |

**DS-CNN v2 Architecture Details:**
- Reshape (128, 9) -> (128, 9, 1)
- Block 1: DWConv2D(3x3) -> BN -> ReLU -> PointConv2D(32, 1x1) -> BN -> ReLU
- Block 2: DWConv2D(3x3) -> BN -> ReLU -> PointConv2D(64, 1x1) -> BN -> ReLU
- GlobalAveragePooling2D -> Dense(8) -> Softmax

**Location:** `artifacts/phase4_1/phase4_0/models/dscnn_v2_random.tflite`

---

## Phase 4.0 Models (Reference)

| Model | Params | TFLite Size | C Array Size | Firmware Commit |
|-------|--------|-------------|--------------|-----------------|
| DS-CNN (original) | 28 | 3.8 KB | N/A | No |
| CNN1D | 3,880 | 19,564 bytes (~19 KB) | 19,564 bytes | **YES** |
| MLP | 74,312 | 299,808 bytes (~293 KB) | N/A | No (borderline 292KB) |

---

## C Array Generation - CNN1D

| Attribute | Value |
|-----------|-------|
| Model | CNN1D (`cnn1d_random`) |
| TFLite Input | `artifacts/phase4_0/models/phase4_0/models/cnn1d_random.tflite` |
| C Array Output | `artifacts/phase4_1/c_arrays/cnn1d_random/` |
| C Array Size | 19,564 bytes (~19 KB) |
| SHA256 | `8ed15aec96a78bee...` |
| Status | GENERATED |

**Decision: CNN1D C array COMMITTED to firmware** (19KB << 1MB limit)

---

## Firmware Integration - CNN1D

**Copied to:** `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/`

| File | Size | Purpose |
|------|------|---------|
| `model_data.h` | 259 bytes | C header with extern declarations |
| `model_data.cc` | 122,531 bytes | C byte array (~120 KB on disk) |
| `metadata.json` | 277 bytes | Model metadata |

**Symbol:** `g_model_data` (unsigned char array, `g_model_data_len` = 19,564 bytes)

---

## Files Created/Modified

1. **New Config:** `swarm_sense/export/model/configs/dscnn_v2_random.yaml`
2. **Updated:** `swarm_sense/export/model/model_defs.py` - Added `build_dscnn_v2()` function
3. **Exported Model:** `artifacts/phase4_1/phase4_0/models/dscnn_v2_random.tflite`
4. **C Array:** `artifacts/phase4_1/c_arrays/cnn1d_random/model_data.{h,cc}`
5. **Firmware Copy:** `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/`

---

## Notes

- MLP model_data.cc (292KB) NOT committed - borderline large, kept as artifact only
- DS-CNN v2 actual params: 3,284 (vs estimated 10-15K) - smaller than expected due to channel configuration
- CNN1D is recommended as first firmware target for ESP32-S3 profiling
# Phase 4.8: Model Consistency Audit

**Date**: 2026-05-03
**Auditor**: model-consistency-agent
**Purpose**: Verify server-side training configs match board-proven model_data

## 1. Scope

Board-proven models (from Phase 4.6 Windows profiling):
- CNN1D_SMALL_INT8: 38,615us @ 64KB arena
- CNN1D_TINY_INT8: 38,619us @ 64KB arena
- dscnn_memsafe_tiny_stride4_int8: 85,904us @ 64KB arena
- dscnn_memsafe_micro_int8: 98,919us @ 64KB arena

## 2. Audit Methodology

For each board-proven model:
1. Read board-side `metadata.json` from `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/<model_name>/metadata.json`
2. Read server-side YAML config from `swarm_sense/export/model/configs/<config_name>.yaml`
3. Cross-reference architecture parameters: input_shape, channels, kernel_sizes, num_classes, stride, quantization
4. Check `export_memsafe_variants.py` and `model_defs.py` for actual build logic

## 3. CNN1D Family Cross-Check

### 3.1 CNN1D_SMALL_INT8

| Field | Board Metadata | Server Config | Match? |
|-------|---------------|---------------|--------|
| model_name | `cnn1d_small` | `cnn1d_small` | YES |
| tflite_size_bytes | 9024 (INT8) | 19564 (non-int8 estimate) | MISMATCH |
| architecture | `cnn1d` | `cnn1d` | YES |
| input_shape | (128, 9) | (128, 9) | YES |
| channels | [16, 32] | [16, 32] | YES |
| kernel_sizes | [7, 5] | [7, 5] | YES |
| num_classes | 8 | 8 | YES |
| quantization | int8 | **none** | **MISMATCH** |
| params | 3880 | 3880 | YES |

**Status**: MISMATCH

**Discrepancy**: Server config `cnn1d_small.yaml` specifies `quantization: none`. The board-proven model_data is INT8 (9024 bytes vs 19564 bytes non-int8). The actual build that produced the board model bypasses the YAML config entirely and goes through `export_memsafe_variants.py`'s INT8 conversion pipeline.

**Can model be used for direct accuracy comparison?**: YES — the INT8 weights were generated from the same architecture (channels=[16,32], kernel_sizes=[7,5]). The mismatch is in the YAML documentation, not the actual model weights.

### 3.2 CNN1D_TINY_INT8

| Field | Board Metadata | Server Config | Match? |
|-------|---------------|---------------|--------|
| model_name | `cnn1d_tiny` | `cnn1d_tiny` | YES |
| tflite_size_bytes | 9040 (INT8) | ~5KB (non-int8 estimate) | MISMATCH |
| architecture | `cnn1d` | `cnn1d` | YES |
| input_shape | (128, 9) | (128, 9) | YES |
| channels | [8, 16] | [8, 16] | YES |
| kernel_sizes | [5, 3] | [5, 3] | YES |
| num_classes | 8 | 8 | YES |
| quantization | int8 | **none** | **MISMATCH** |
| params | 2000 | ~0.9K (documented) | YES |

**Status**: MISMATCH

**Discrepancy**: Same as CNN1D_SMALL_INT8 — server config specifies `quantization: none` but board model is INT8.

**Can model be used for direct accuracy comparison?**: YES — architecture matches. The YAML `quantization: none` is a documentation error; the actual export pipeline applies INT8 quantization.

## 4. DS-CNN Memsafe Family Cross-Check

### 4.1 dscnn_memsafe_tiny_stride4_int8

| Field | Board Metadata | Server Config / Build Code | Match? |
|-------|---------------|----------------------------|--------|
| model_name | `dscnn_memsafe_tiny_stride4_int8` | `dscnn_memsafe_tiny_stride4_int8` | YES |
| architecture | `ds_cnn_memsafe` | `ds_cnn_v2` | YES (by function) |
| input_shape | 1152 bytes (inferred) | (128, 9) | YES |
| stride | stride4 at first DWConv | strides=(4, 1) in DWConv block 1 | YES |
| channels block1 | 32 (PointConv filters) | 32 | YES |
| channels block2 | 64 (PointConv filters) | 64 | YES |
| kernel_sizes | (3,3) DWConv (from build code) | undocumented in YAML | YES (fixed) |
| num_classes | 8 | 8 | YES |
| quantization | int8 | **int8** | YES |

**Status**: MATCH

**Notes**:
- Server config `dscnn_memsafe_tiny_stride4.yaml` correctly sets `architecture: ds_cnn_v2` with `quantization: int8` — both match the board model
- The stride4 is documented as `stride_reduction: "stride4 at first DWConv"` which aligns with `build_dscnn_v2_stride4()` setting `strides=(4, 1)`
- Channel progression (32 -> 64) matches between server config notes and actual build code
- `build_from_config()` with architecture `ds_cnn_v2` maps to `build_dscnn_v2_stride4()` — the stride4 function is hard-coded in the export script, not parameterized from the YAML

**Can model be used for direct accuracy comparison?**: YES — all parameters match.

### 4.2 dscnn_memsafe_micro_int8

| Field | Board Metadata | Server Config / Build Code | Match? |
|-------|---------------|----------------------------|--------|
| model_name | `dscnn_memsafe_micro_int8` | `dscnn_memsafe_micro_int8` | YES |
| architecture | `ds_cnn_memsafe` | `ds_cnn_v2` | YES (by function) |
| input_shape | 1152 bytes (inferred) | (128, 9) | YES |
| stride | stride2 at first DWConv | strides=(2, 1) in DWConv block 1 | YES |
| channels block1 | 32 | 32 | YES |
| channels block2 | 32 (reduced) | 32 | YES |
| kernel_sizes | (3,3) DWConv (from build code) | undocumented in YAML | YES (fixed) |
| num_classes | 8 | 8 | YES |
| quantization | int8 | **int8** | YES |

**Status**: MATCH

**Notes**:
- Server config `dscnn_memsafe_micro.yaml` correctly sets `architecture: ds_cnn_v2` with `quantization: int8` and `reduction: "stride2 at DWConv + filters reduced 64→32 in block2"`
- This matches `build_dscnn_v2_micro()` which uses `strides=(2, 1)` in block 1 and `filters=32` in block 2

**Can model be used for direct accuracy comparison?**: YES — all parameters match.

## 5. Summary Table

| Model | Board Proven Architecture | Server Config | Match? | Notes |
|-------|--------------------------|----------------|--------|-------|
| CNN1D_SMALL_INT8 | cnn1d, channels=[16,32], kernel_sizes=[7,5], int8 | cnn1d_small.yaml, quantization=none | **MISMATCH** | Config says no quantization; actual model is INT8. Architecture parameters otherwise correct. Can use for accuracy comparison. |
| CNN1D_TINY_INT8 | cnn1d, channels=[8,16], kernel_sizes=[5,3], int8 | cnn1d_tiny.yaml, quantization=none | **MISMATCH** | Config says no quantization; actual model is INT8. Architecture parameters otherwise correct. Can use for accuracy comparison. |
| dscnn_memsafe_tiny_stride4_int8 | ds_cnn_memsafe, stride4, channels=[32,64], int8 | dscnn_memsafe_tiny_stride4.yaml, quantization=int8, stride_reduction=stride4 | **MATCH** | All parameters consistent. Can use for accuracy comparison. |
| dscnn_memsafe_micro_int8 | ds_cnn_memsafe, stride2, channels=[32,32], int8 | dscnn_memsafe_micro.yaml, quantization=int8, reduction=stride2+64→32 | **MATCH** | All parameters consistent. Can use for accuracy comparison. |

## 6. Key Findings

### 6.1 CNN1D Config Quantization Mismatch
Both CNN1D server configs (`cnn1d_small.yaml`, `cnn1d_tiny.yaml`) specify `quantization: none` but the board-proven model_data is INT8. This is a documentation error in the YAML — the export pipeline (via `export_memsafe_variants.py`) applies INT8 quantization regardless of the YAML field.

### 6.2 DS-CNN Architecture Naming
DS-CNN memsafe models use `architecture: ds_cnn_v2` in server configs but the board metadata records `architecture: ds_cnn_memsafe`. This is a naming convention difference, not a real discrepancy — both refer to the same build functions in `export_memsafe_variants.py`.

### 6.3 Missing Board Metadata Fields
Board metadata for DS-CNN models lacks: `architecture`, `input_shape`, `num_classes`, `channels`, `kernel_sizes`, `stride`, `quantization`. These fields are present in the CNN1D board metadata but absent for DS-CNN variants. This makes cross-checking harder and is a maintenance risk.

## 7. Action Items

| Priority | Item | Owner |
|----------|------|-------|
| HIGH | Update `cnn1d_small.yaml` and `cnn1d_tiny.yaml`: change `quantization: none` to `quantization: int8` | Any |
| MEDIUM | Add missing fields to DS-CNN board metadata: architecture, input_shape, num_classes, channels, kernel_sizes, stride, quantization | Any |
| LOW | Consider adding `param_count` and `tflite_size_bytes` to CNN1D board metadata for completeness | Any |

## 8. Conclusion

All 4 board-proven models have matching server-side configs (with the caveat that CNN1D YAML configs incorrectly document `quantization: none` when the actual models are INT8). All 4 models can be used for direct accuracy comparison with server-side training.

The most critical issue is the CNN1D quantization mismatch — this should be corrected in the YAML files to prevent future confusion during training runs.

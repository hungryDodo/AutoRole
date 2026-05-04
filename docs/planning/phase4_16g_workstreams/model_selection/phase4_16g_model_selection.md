# Phase 4.16g Model Selection

## Goal
Make model options clear and non-confusing in the CMakeLists.txt and Kconfig, with explicit model names that reflect their dtype and training toolchain.

## Changes Made

### D1: CMakeLists.txt (`firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt`)

Renamed and added model options:

| Old Name | New Name | Notes |
|---|---|---|
| `CNN1D_SMALL_PAMAP2` | `CNN1D_SMALL_PAMAP2_FLOAT32` | Float32, board-tested invoke=49.1ms, fallback |
| _(new)_ | `CNN1D_SMALL_PAMAP2_INT8_TF215` | INT8 via TF 2.15.1, recommended next test |
| `CNN1D_SMALL_PAMAP2_INT8` | _(kept)_ | Legacy, artifact is Float32 despite name (misleading, preserved for compat) |
| `DSCNN_V2_SMALL_INT8` | _(removed from default)_ | No longer default |

**Default changed from** `DSCNN_V2_SMALL_INT8` **to** `CNN1D_SMALL_PAMAP2_INT8_TF215` for Phase 4.16h.

New canonical INT8 path:
```
CNN1D_SMALL_PAMAP2_INT8_TF215
  MODEL_DATA_DIR = model_data/cnn1d_small_pamap2_int8_tf215
  MODEL_NAME = cnn1d_small_pamap2_int8_tf215
  QUANTIZATION = int8
```

### D2: Kconfig.projbuild (`firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/Kconfig.projbuild`)

- Default changed from `DSCNN_V2_SMALL` to `CNN1D_SMALL_PAMAP2_INT8_TF215`
- Help text updated to list all available models with clearer descriptions

### D3: Expected Boot Logs

The firmware will log on model init:
```
MODEL_NAME=cnn1d_small_pamap2_int8_tf215
MODEL_DTYPE=int8
MODEL_INPUT_SHAPE=100x27
ARTIFACT_FORMAT=TFLITE_FLATBUFFER
TRAINED=true
TFLITE_SCHEMA_VERSION=3
MODEL_BACKEND=TFLM_REAL
```

These fields come from `metadata.json` in the `cnn1d_small_pamap2_int8_tf215` directory.

### D4: Tests (`tests/test_phase4_16g_model_selection.py`)

15 tests covering:
- `CNN1D_SMALL_PAMAP2_INT8_TF215` exists in CMakeLists
- `CNN1D_SMALL_PAMAP2_FLOAT32` exists in CMakeLists
- Legacy `CNN1D_SMALL_INT8` (UCI-HAR 128x9 shape) is not default
- Default is `CNN1D_SMALL_PAMAP2_INT8_TF215`
- `model_data.cc` exists in `cnn1d_small_pamap2_int8_tf215` directory
- Kconfig.projbuild updated with both new options
- Metadata validates: dtype=int8, quantization=int8, trained=true, input_shape=[1,100,27]

## Test Results

```
15 passed in 0.38s
```

## Summary

Model naming is now unambiguous:

- **`CNN1D_SMALL_PAMAP2_FLOAT32`**: Float32, board-tested
- **`CNN1D_SMALL_PAMAP2_INT8_TF215`**: INT8 via TF 2.15.1, recommended next test (default)
- **`CNN1D_SMALL_INT8`**: Legacy UCI-HAR shape (128x9), not for PAMAP2

The misleading `CNN1D_SMALL_PAMAP2_INT8` name (which used Float32 artifact) is preserved for backward compatibility but clearly commented as legacy/misleading in the CMakeLists.txt header.
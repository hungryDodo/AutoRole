# Phase 4.16d: Firmware Integration

## Current State

### CMakeLists.txt (model_data/cnn1d_small_pamap2_int8 path is present)
- Line 82-85: `CNN1D_SMALL_PAMAP2_INT8` is defined with:
  - `MODEL_DATA_DIR = model_data/cnn1d_small_pamap2_int8`
  - `MODEL_NAME = cnn1d_small_pamap2`
  - `QUANTIZATION = int8`
- Default model (line 30): `DSCNN_V2_SMALL_INT8` - not PAMAP2

### Kconfig.projbuild
- Line 29: Default model string is `DSCNN_V2_SMALL`
- Does NOT list `CNN1D_SMALL_PAMAP2_INT8` as an option in the help text

### Metadata.json (cnn1d_small_pamap2_int8)
- `trained: false` - placeholder, not a real trained artifact
- `status: untrained`
- `sha256: placeholder-sha256-pending-generation`
- `generated_by: phase4_16b_placeholder`

## What Needs Updating

### E2: Default model selection
The default model is `DSCNN_V2_SMALL_INT8`. For Phase 4.16d real PAMAP2 validation, the default should be `CNN1D_SMALL_PAMAP2_INT8` once the trained artifact exists.

CMakeLists.txt line 30:
```cmake
set(AUTOROE_MODEL_PROFILER_MODEL "DSCNN_V2_SMALL_INT8" CACHE STRING "Model to build")
```

Should optionally be changed to `CNN1D_SMALL_PAMAP2_INT8` when ready.

### E3: Metadata log expectation
When firmware boots with real PAMAP2 artifact, logs should show:
```
MODEL_NAME=cnn1d_small_pamap2_int8
ARTIFACT_FORMAT=TFLITE_FLATBUFFER
TRAINED=true
```

Current metadata has `trained: false`, `status: untrained` - placeholder state.

## Expected Log Output (Real Artifact)

```
Model Profiler Model: CNN1D_SMALL_PAMAP2_INT8
Model data directory: model_data/cnn1d_small_pamap2_int8
Model name: cnn1d_small_pamap2
Quantization: int8
```

The `MODEL_NAME` in logs will be `cnn1d_small_pamap2` (from CMakeLists line 84), not `cnn1d_small_pamap2_int8`. This is by design - the `_int8` suffix identifies the quantized variant, but the model name itself does not include `_int8`.

## Legacy Artifact Protection

The CMakeLists.txt error message (line 88) lists valid options including `CNN1D_SMALL_PAMAP2_INT8`. Any attempt to use placeholder artifacts (e.g., `cnn1d_small` without `_int8` suffix) will fail at build time because:

1. `model_data.cc` existence is verified (lines 101-105)
2. Only explicitly allowed model strings compile successfully
3. The `CNN1D_SMALL_PAMAP2_INT8` entry explicitly targets the PAMAP2-specific artifact directory

## Test Status

Tests in `tests/test_phase4_16d_firmware_integration.py` verify:
1. `CNN1D_SMALL_PAMAP2_INT8` is present in CMakeLists.txt
2. Required files exist: `model.tflite`, `metadata.json`, `model_data.cc`
3. Metadata has required fields: `trained=true`, `not_state_dict=true`, `artifact_format=tflite_flatbuffer`

Note: Current `metadata.json` has `trained: false` (placeholder). Tests will fail until real trained artifact replaces placeholder.
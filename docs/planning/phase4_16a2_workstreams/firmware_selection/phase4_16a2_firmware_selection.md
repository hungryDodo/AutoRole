# Phase 4.16a2 Firmware Model Selection

## Overview

This document describes the firmware model selection mechanism for Phase 4.16b, which targets the PAMAP2 dataset with CNN1D small INT8 model.

## CMake Option

**Option Name**: `AUTOROE_MODEL_PROFILER_MODEL`

**Location**: `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt`

**Default Value**: `CNN1D_SMALL_PAMAP2_INT8`

**All Valid Options**:
- `CNN1D_SMALL_PAMAP2_INT8` - CNN1D small INT8 for PAMAP2 [100,27] (Phase 4.16b default)
- `CNN1D_SMALL_INT8` - CNN1D small INT8 for UCI-HAR [128,9] (LEGACY)
- `CNN1D_TINY_INT8` - CNN1D tiny INT8
- `DSCNN_V2_SMALL_INT8` - Depthwise Separable CNN v2 small INT8
- `DSCNN_V2_TINY_INT8` - Depthwise Separable CNN v2 tiny INT8
- `DSCNN_MEMSAFE_STRIDE2_INT8` - Memory-safe DSCNN stride2
- `DSCNN_MEMSAFE_MICRO_INT8` - Memory-safe DSCNN micro
- `DSCNN_MEMSAFE_TINY_STRIDE4_INT8` - Memory-safe DSCNN tiny stride4
- `CNN1D_SMALL` - CNN1D small float32
- `DSCNN_V2_SMALL` - Depthwise Separable CNN v2 small float32
- `SINE` - Hello world sine model (sanity check only)

## Kconfig Option

**Option Name**: `CONFIG_AUTOROE_MODEL_PROFILER_MODEL`

**Location**: `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/Kconfig.projbuild`

**Menu Path**: `SwarmSense Model Profiler` -> `Model to use for profiling`

## Build Command

To build with the default PAMAP2 model:

```bash
cd firmware/esp32s3_swarmsense
idf.py build
```

To explicitly select CNN1D_SMALL_PAMAP2_INT8:

```bash
idf.py build -DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8
```

To select a different model (e.g., legacy UCI-HAR):

```bash
idf.py build -DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_INT8
```

## Expected Monitor Logs

When building with the default CNN1D_SMALL_PAMAP2_INT8 model, the firmware logs should show:

```
Model Profiler Model: CNN1D_SMALL_PAMAP2_INT8
Model data directory: model_data/cnn1d_small_pamap2_int8
Model name: cnn1d_small_pamap2
Quantization: int8
```

During runtime, the MODEL_NAME should be `cnn1d_small_pamap2_int8`:

```
MODEL_NAME=cnn1d_small_pamap2_int8
```

## Legacy Model Protection

The legacy `cnn1d_small_int8` model (UCI-HAR [128,9]) is explicitly marked as legacy in its metadata:

```json
{
  "legacy_shape": true,
  "legacy_note": "UCI-HAR [128,9] shape - use CNN1D_SMALL_PAMAP2_INT8 for PAMAP2 [100,27]"
}
```

The default model is now `CNN1D_SMALL_PAMAP2_INT8` which targets PAMAP2 [100,27] shape.

## Artifact Location

**New PAMAP2 Artifact**:
```
firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/
```

**Legacy UCI-HAR Artifact**:
```
firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_int8/
```

## Shape Differences

| Model | Dataset | Timesteps | Channels |
|-------|---------|-----------|----------|
| CNN1D_SMALL_PAMAP2_INT8 | PAMAP2 | 100 | 27 |
| CNN1D_SMALL_INT8 (legacy) | UCI-HAR | 128 | 9 |

## sdkconfig.defaults Settings

The default model selection is set in `firmware/esp32s3_swarmsense/sdkconfig.defaults`:

```
CONFIG_AUTOROE_MODEL_PROFILER_ENABLE=y
CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y
CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES=65536
CONFIG_AUTOROE_MODEL_PROFILER_MODEL="CNN1D_SMALL_PAMAP2_INT8"
```

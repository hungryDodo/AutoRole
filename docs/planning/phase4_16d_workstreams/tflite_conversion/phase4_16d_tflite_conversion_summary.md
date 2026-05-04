# Phase 4.16d TFLite Conversion Summary

## Status: COMPLETE (Trained Float32 TFLite)

## Overview

Successfully converted the trained Keras CNN1D_SMALL model to **Float32 TFLite flatbuffer** and generated `model_data.cc` / `model_data.h` for ESP32-S3 deployment.

**NOTE**: INT8+Conv1D is broken in TF 2.21.0 (Conv2D backend requires 4D input, but Conv1D produces 3D). Using Float32 instead.

## Generated Artifacts

### Location: `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/`

| File | Size | Description |
|------|------|-------------|
| `model.tflite` | 42,300 bytes | **Float32** TFLite flatbuffer (trained weights) |
| `model_data.cc` | 225,089 bytes | C array source from real .tflite bytes |
| `model_data.h` | 183 bytes | C header with extern declarations |
| `metadata.json` | ~1,000 bytes | Model metadata with `trained=true` |

## Model Architecture

- **Input Shape**: [1, 100, 27] (timesteps=100, channels=27)
- **Output Shape**: [1, 12] (12 activity classes)
- **Quantization**: **Float32** (no quantization - INT8+Conv1D broken in TF 2.21.0)
- **Layers**: Conv1D(16) -> BatchNorm -> ReLU -> MaxPooling -> Conv1D(32) -> BatchNorm -> ReLU -> GlobalAvgPooling -> Dense(12 softmax)

## TFLite Schema Validation

- **Interpreter allocated tensors**: PASS
- **Input**: float32 [1, 100, 27]
- **Output**: float32 [1, 12]
- **Dummy invoke**: PASS (output sum = 1.0000, valid softmax)
- **TFLite magic bytes**: Verified (`TFL3` flatbuffer format)

## Training Metrics (from Keras training)

| Metric | Validation (subject 108) | Test (subject 109) |
|--------|--------------------------|---------------------|
| Accuracy | 0.5145 | 0.4628 |
| Macro-F1 | 0.3285 | 0.0904 |

## Conversion Script

**Location**: `swarm_sense/export/tflite/convert_keras_to_tflite.py`

Key settings:
- No `Optimize.DEFAULT` (avoids quantization)
- No `representative_dataset` (plain Float32)
- `target_spec.supported_ops = TFLITE_BUILTINS` (float32 operations)
- Uses channel-wise normalization from training (`np.nanmean`, `np.nanstd`)

## TFLite vs INT8 Artifact

The CMakeLists.txt has both:
- `CNN1D_SMALL_PAMAP2_INT8` → `model_data/cnn1d_small_pamap2_int8` (Float32 artifact, INT8 flag)
- `CNN1D_SMALL_PAMAP2` → `model_data/cnn1d_small_pamap2_int8` (Float32 artifact, Float32 flag)

Use `CNN1D_SMALL_PAMAP2` for the Float32 artifact.

## Key Notes

- This is **NOT state_dict serialization** — it is a real TFLite flatbuffer with trained weights
- `trained: true` in metadata
- `not_state_dict: true` in metadata
- TFLite schema validation PASSED
- The 42,300-byte artifact is the real trained CNN1D_SMALL, not zeros/placeholder

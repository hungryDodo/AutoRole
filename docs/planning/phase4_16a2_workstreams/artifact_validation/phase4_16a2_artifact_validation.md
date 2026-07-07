# Phase 4.16a2 Artifact Validation

## Overview

This document describes the validation procedures for the CNN1D_SMALL [100,27] TFLite artifact.

## Artifact Location

```
firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/
```

## Shape Validation

- **Input timesteps**: 100
- **Input channels**: 27
- **Expected batch size**: 1

The artifact must have `metadata.json` with:
- `input_timesteps: 100`
- `input_channels: 27`

## Dtype Validation

- **Quantized INT8 model**: Uses int8 quantization for efficient edge inference
- **Input dtype**: int8
- **Output dtype**: int8

## Quantization Validation

- Model uses post-training integer quantization
- Quantization parameters stored in metadata
- Input/weight quantization scales validated during model conversion

## Limitations

### NOT Trained Accuracy Test

- The artifact may be in **untrained state** (random weights)
- **Board latency tests are valid** with untrained weights
- **Accuracy claims are NOT valid** until trained weights are loaded
- Check `metadata.json` field `trained: false` before making accuracy claims

### What IS Valid

- Model structure and layer configuration
- Input/output tensor shapes
- Firmware compilation and deployment
- Inference latency measurements on target hardware

### What is NOT Valid

- Accuracy metrics
- Confusion matrix results
- Training convergence claims
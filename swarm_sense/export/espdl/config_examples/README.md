# ESP-DL Model Conversion Configs — Placeholders

This directory would contain model-specific conversion configurations for ESP-PPQ.

## File Naming Convention

`{model_name}_{window_size}_{channels}.yaml`

## Planned Configs

### `cnn1d_128_9.yaml`
CNN1D with 128-sample window, 9 channels (3-node × 3-axis sensor data).
- Hidden channels: 32
- Quantization: INT8 symmetric
- Target: ESP32-S3

### `dscnn_500_9.yaml`
DS-CNN with MHEALTH 500-sample window, 9 channels.
- Hidden channels: 64
- Requires BatchNorm folding (preprocessing step)
- Quantization: INT8 symmetric
- Target: ESP32-S3

### `dscnn_tiny_512_9.yaml`
Tiny DS-CNN with synthetic 512-sample window, 9 channels.
- Hidden channels: 32
- Requires BatchNorm folding
- Quantization: INT8 symmetric
- Target: ESP32-S3

## Usage

These configs would be used by the ESP-PPQ quantization script:

```bash
python -m esp_ppq.quantize \
    --config config_examples/cnn1d_128_9.yaml \
    --model /path/to/cnn1d.onnx \
    --output /path/to/output/
```

## Status

Placeholder only — ESP-DL branch decision is **NO** per Phase 4.3 assessment.
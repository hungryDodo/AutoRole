# INT8 Model Data Directory

This directory contains quantized INT8 model files for the ESP32-S3 Swarmsense firmware.

## Purpose

The actual model data files (`.tflite` and `_metadata.json`) are generated on a Windows
machine with TensorFlow installed. This directory is the destination for those files when
they are deployed to the firmware repository.

## Workflow for Generating Real Models

1. **On Windows with TensorFlow installed:**

   ```bash
   cd swarm_sense/export
   python model_export_cli.py --model cnn1d_small --quantization int8 --out ./output
   python model_export_cli.py --model cnn1d_tiny --quantization int8 --out ./output
   python model_export_cli.py --model dscnn_v2_small --quantization int8 --out ./output
   python model_export_cli.py --model dscnn_v2_tiny --quantization int8 --out ./output
   ```

2. **Copy generated files to this directory:**

   ```bash
   # From Windows machine, copy these files to:
   # firmware/esp32s3_swarmsense/components/swarmsense_model/model_data_int8/
   #
   # Files to copy:
   # - cnn1d_small_int8.tflite + cnn1d_small_int8_metadata.json
   # - cnn1d_tiny_int8.tflite + cnn1d_tiny_int8_metadata.json
   # - dscnn_v2_small_int8.tflite + dscnn_v2_small_int8_metadata.json
   # - dscnn_v2_tiny_int8.tflite + dscnn_v2_tiny_int8_metadata.json
   ```

3. **Build firmware with INT8 models:**

   The model data is loaded by `model_data.c` which reads files from this directory.

## Model Specifications

| Model | Arena Size | Expected Invoke Time | Notes |
|-------|-----------|---------------------|-------|
| cnn1d_tiny | 32KB | ~50ms | Smallest model |
| cnn1d_small | 64KB | ~87ms | Board-proven at FP32 |
| dscnn_v2_tiny | 64KB | ~80ms | Good accuracy |
| dscnn_v2_small | 128KB | ~120ms | Highest accuracy |

## Arena Size Notes

- ESP32-S3 has 128KB DRAM total
- Tensor Arena must be sized for model activation + temporary working memory
- INT8 models use ~74KB peak vs ~295KB for FP32 DS-CNN v2
- Recommended safety margin: 10-20% above measured peak

## Metadata Files

Each model has a corresponding `_metadata.json` file containing:

```json
{
  "model_name": "cnn1d_small",
  "quantization": "int8",
  "tflite_file": "cnn1d_small_int8.tflite",
  "model_size_bytes": 9024,
  "input_tensors": [...],
  "output_tensors": [...],
  "quantization_info": {...}
}
```

The metadata is read at runtime to configure the TFLM interpreter correctly.

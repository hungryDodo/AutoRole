# Phase 4.3: TFLM INT8 Export Pipeline — Status Summary

**Date**: 2026/05/02
**Status**: INT8 pipeline implemented; all 4 model variants generated

---

## 1. INT8 Export Pipeline Status

| Item | Status |
|------|--------|
| `--quantization int8` argument | Implemented in `export_tflite.py` |
| `tf.lite.Optimize.DEFAULT` optimization | Applied |
| Representative dataset (synthetic, random [0,1]) | Applied |
| INT8 input/output dtype | Applied |
| Quantization metadata (scale, zero_point) | Extracted via TF Lite Interpreter |
| Output artifacts | `{model}_int8.tflite` + `{model}_int8_meta.json` |

### Key Implementation Details

**INT8 conversion path**: `from_concrete_functions` instead of `from_keras_model`
- `from_keras_model()` for INT8 uses a SavedModel intermediate path that fails on:
  - DS-CNN v2 Reshape (3D to 4D): `reshape.cc` element count mismatch
  - CNN1D Conv1D: `conv.cc` expects 4D input but gets 3D
- Concrete function approach (`@tf.function` + `get_concrete_function`) preserves tensor shapes correctly

**Representative dataset**: Synthetic random floats in [0,1], 100 samples
- Sufficient for structural validation
- For production accuracy, replace with real HAR sensor data

---

## 2. INT8 Variants Generated

| Model | INT8 File | Size (bytes) | FP32 Size | Compression |
|-------|-----------|-------------|-----------|-------------|
| `dscnn_v2_small_int8` | `phase4_3/models/dscnn_v2_small_int8.tflite` | 10,776 | 16,864 | **64%** |
| `dscnn_v2_tiny_int8` | `phase4_3/models/dscnn_v2_tiny_int8.tflite` | 10,848 | ~16,864 | **64%** |
| `cnn1d_small_int8` | `phase4_3/models/cnn1d_small_int8.tflite` | 9,024 | 19,564 | **46%** |
| `cnn1d_tiny_int8` | `phase4_3/models/cnn1d_tiny_int8.tflite` | 9,040 | ~19,564 | **46%** |

### INT8 Metadata (from `_meta.json`)

| Model | Input Scale | Input ZP | Output Scale | Output ZP |
|-------|-------------|----------|--------------|-----------|
| `dscnn_v2_small` | 0.0039215 | -128 | 0.0039063 | -128 |
| `dscnn_v2_tiny` | 0.0039215 | -128 | 0.0039063 | -128 |
| `cnn1d_small` | 0.0039215 | -128 | 0.0007152 | 39 |
| `cnn1d_tiny` | 0.0039215 | -128 | 0.0005357 | 80 |

---

## 3. Expected Arena Reduction from FP32 to INT8

| Model | FP32 Peak Tensor | INT8 Peak Tensor | Arena Reduction |
|-------|-----------------|------------------|-----------------|
| `dscnn_v2_small` | ~295 KB (RAM-blocked) | ~74 KB (est.) | **~4×** |
| `dscnn_v2_tiny` | ~295 KB (RAM-blocked) | ~74 KB (est.) | **~4×** |
| `cnn1d_small` | ~16 KB (proven in 64KB) | ~4 KB (est.) | **~4×** |
| `cnn1d_tiny` | ~16 KB (proven in 64KB) | ~4 KB (est.) | **~4×** |

**DS-CNN v2 small INT8**: Peak tensor drops from ~295KB to ~74KB, which should fit in the 64KB-128KB arena range (vs FP32 which failed even at 192KB).

---

## 4. INT8 Input/Output Handling

### Input
- **Dtype**: `int8`
- **Range**: [-128, 127] mapped to float via `scale * (q - zero_point)`
- **Input scale**: 0.0039215 (= 1/255), zero_point = -128
- **Pre-processing**: Firmware must quantize float sensor data to int8 before inference

### Output
- **Dtype**: `int8`
- **Post-processing**: Firmware must dequantize to float before softmax:
  ```
  float_output = output_scale * (int8_output - output_zero_point)
  ```
- **Softmax**: Must run in float32 on ESP32-S3 (TFLM `Softmax` op requires float input)

### Firmware Quantization Formula
```c
// Quantize sensor input for INT8 model
int8_t quantize_sensor(float sample) {
    return (int8_t)round(sample / input_scale) + input_zero_point;
}

// Dequantize model output for softmax
float dequantize_output(int8_t q) {
    return output_scale * (q - output_zero_point);
}
```

---

## 5. Comparison to CNN1D FP32 Baseline

| Metric | CNN1D small FP32 (Phase 4.2c) | CNN1D small INT8 (est.) |
|--------|-------------------------------|-------------------------|
| **invoke_us** | 86,606 us (86.6 ms) | TBD (likely faster) |
| **Arena** | 64 KB sufficient | 16-32 KB expected |
| **TFLite size** | 19,564 bytes | 9,024 bytes (46%) |
| **Input dtype** | float32 | int8 |
| **Output dtype** | float32 | int8 |
| **Peak tensor** | ~16 KB | ~4 KB |

---

## 6. TFLM Route Blockers (Remaining)

| Blocker | Severity | Resolution |
|---------|----------|------------|
| DS-CNN v2 INT8 not yet board-profiled | High | Ship INT8 artifacts to Windows; profile |
| Softmax requires float32 even for INT8 models | Medium | TFLM `Softmax` accepts int8 input internally but output is float; arena must account for this |
| CNN1D INT8 invoke time unknown | Medium | Board profiling on Windows required |
| ESP-NN INT8 kernel support not verified | Medium | Check if esp-nn delegates int8 ops on ESP32-S3 |
| Partition binary near capacity (~987KB with 20-op resolver) | Low | May need partition resize or op resolver pruning |

---

## 7. Next Steps

1. **Windows board profiling** for all 4 INT8 variants
2. **Verify ESP-NN** handles INT8 ops on ESP32-S3 (may need `TfLiteEspressifNNDelegate` with INT8 flag)
3. **Firmware integration** of INT8 quantization/dequantization helpers
4. **Arena sizing**: Start at 32KB for INT8 models, scale up if tensor_alloc_failed

---

## 8. Artifact Locations

```
artifacts/phase4_3/models/
  cnn1d_small_int8.tflite           # 9,024 bytes
  cnn1d_small_int8_meta.json
  cnn1d_tiny_int8.tflite            # 9,040 bytes
  cnn1d_tiny_int8_meta.json
  dscnn_v2_small_int8.tflite        # 10,776 bytes
  dscnn_v2_small_int8_meta.json
  dscnn_v2_tiny_int8.tflite         # 10,848 bytes
  dscnn_v2_tiny_int8_meta.json
```

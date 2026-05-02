# Phase 4.4-v3b Model Runtime Audit

**Date:** 2026-05-02
**Working Directory:** /home/appuser/AutoRole

---

## 1. INT8 Model Data Status

### 1.1 Which model_data files currently exist?

**No model data files exist.** The `model_data_int8/` directory contains only the README.md file. No `.tflite` or `_metadata.json` files are present.

### 1.2 Directory structure

```
firmware/esp32s3_swarmsense/components/swarmsense_model/
  include/
    swarmsense_model.h
  model_data_int8/
    README.md          <-- only file
  swarmsense_model_stub.c
  CMakeLists.txt
```

### 1.3 Is README.md the only file in model_data_int8/?

**Yes.** The directory contains only `README.md`, which documents:
- The intended workflow for generating real models on Windows with TensorFlow
- Model specifications (arena sizes, invoke times)
- Metadata file format
- The fact that actual model files must be generated elsewhere

### 1.4 Expected model sizes per candidate

From `esp32_model_config.yaml` and `README.md`:

| Model | Arena Size | Expected Invoke Time | Peak Tensor (INT8) |
|-------|-----------|---------------------|-------------------|
| cnn1d_tiny | 32KB | ~50ms | ~18KB (est.) |
| cnn1d_small | 64KB | ~87ms | ~37KB (est.) |
| dscnn_v2_tiny | 64KB | ~80ms | ~37KB (est.) |
| dscnn_v2_small | 128KB | ~120ms | ~74KB (INT8) vs ~295KB (FP32) |

---

## 2. Model Config (`esp32_model_config.yaml`)

### 2.1 Models defined

Four models are defined:

1. **cnn1d_small** - CNN1D Small
2. **cnn1d_tiny** - CNN1D Tiny (fastest, low-power)
3. **dscnn_v2_small** - DS-CNN v2 Small (highest accuracy, FP32 blocked)
4. **dscnn_v2_tiny** - DS-CNN v2 Tiny (good accuracy/performance trade-off)

### 2.2 Per-model parameters

| Model | arena_size_kb | expected_invoke_ms | quantization | input_shape | output_classes |
|-------|---------------|-------------------|--------------|-------------|----------------|
| cnn1d_small | 64 | 87 | int8 | [1, 128, 9] | 6 |
| cnn1d_tiny | 32 | 50 | int8 | [1, 64, 9] | 6 |
| dscnn_v2_small | 128 | 120 | int8 | [1, 128, 9] | 6 |
| dscnn_v2_tiny | 64 | 80 | int8 | [1, 64, 9] | 6 |

All models share quantization info: `input_scale: 0.007843137, input_zero_point: -128`.

### 2.3 Default board target

The global `esp32s3` target is set with:
- `tensor_arena_alignment`: 64 bytes (must be 64-byte aligned)
- `max_arena_size_kb`: 128

---

## 3. Build System (`CMakeLists.txt`)

### 3.1 Does it support model selection via CMake cache variables?

**No.** The component's CMakeLists.txt is minimal:

```cmake
idf_component_register(
    SRCS "swarmsense_model_stub.c"
    INCLUDE_DIRS "include"
    REQUIRES
)
```

It registers only `swarmsense_model_stub.c` as the source. There is no model selection via CMake cache variables such as `DSCNN_V2_SMALL_INT8` or `CNN1D_SMALL_INT8`.

### 3.2 How does model selection work?

**It does not work.** The current implementation is a stub only. The `swarmsense_model_stub.c` provides a synthetic inference that rotates through labels without any real model data.

### 3.3 Does it support building with different partitions?

**No.** The CMakeLists.txt does not reference partition tables. Partition selection is handled at the project level, not the component level.

---

## 4. INT8 Export Pipeline

### 4.1 Does `int8_export.py` use `from_concrete_functions` for stability?

**Code is present but commented out.** The pipeline has the structure for using `from_concrete_functions`:

```python
# converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
```

This is commented out (lines 154-159) in a placeholder implementation that only writes `b"TFL3"` as a stub file.

### 4.2 Does it apply representative dataset calibration?

**Code structure is present but commented out.** The pipeline has:

```python
# converter.representative_dataset = representative_dataset
```

The `generate_representative_dataset()` function exists and returns a valid generator, but it is not invoked in the actual export flow.

### 4.3 Is real TensorFlow required?

**Yes.** The `esp32_model_config.yaml` explicitly states:

```yaml
export:
  requires_tf_windows: true
  note: "Real model data requires Windows with TensorFlow installed"
```

The server environment does not have TensorFlow. Real INT8 model generation requires:
- Windows machine
- TensorFlow installed
- Running `model_export_cli.py --model <name> --quantization int8 --out ./output`

---

## 5. ESP-DL Route Assessment

### 5.1 Is `espdl_model.h` stub-only?

**File does not exist.** The referenced `firmware/esp32s3_swarmsense/components/swarmsense_model/espdl_model.h` was not found anywhere in the project.

### 5.2 What functions are declared?

N/A - the file does not exist.

### 5.3 What would be needed to make it build-ready?

The ESP-DL route is documented as **"Research complete; no active implementation branch"** in `/home/appuser/AutoRole/swarm_sense/export/espdl/README.md`. To make it build-ready:

1. Create `espdl_model.h` and `espdl_model.c` with function declarations
2. Implement TVM-based PyTorch to ONNX to .espdl conversion
3. Create `fold_batchnorm.py` utility for DS-CNN (BatchNorm not supported in ESP-DL)
4. Validate CNN1D conversion first (no BatchNorm)
5. Set up ESP-DL toolchain in Docker container

**Critical limitations documented:**
- No BatchNorm support (must pre-fold)
- No lazy loading (entire model at startup)
- No dynamic batch (batch_size must be 1)
- DS-CNN requires preprocessing for quantization

---

## 6. Windows Test Order Recommendation

### 6.1 Primary model for first board test

**CNN1D Small (cnn1d_small)** - recommended for first test because:
- 64KB arena fits comfortably within ESP32-S3 memory
- "Board-proven at FP32" per config documentation
- Fastest path to working inference

### 6.2 Arena sizes to test (32/64/96/128KB)

| Test Order | Arena Size | Models to Test |
|------------|------------|---------------|
| 1 | 64KB | cnn1d_small, dscnn_v2_tiny |
| 2 | 32KB | cnn1d_tiny |
| 3 | 128KB | dscnn_v2_small |

Testing at 96KB is optional intermediate step if 64KB succeeds and 128KB has issues.

### 6.3 Which models are safe for which arena sizes

| Arena Size | Safe Models | Marginal | Risky |
|------------|------------|----------|-------|
| 32KB | cnn1d_tiny | - | all others |
| 64KB | cnn1d_small, dscnn_v2_tiny | - | dscnn_v2_small |
| 128KB | all models | - | - |

---

## 7. Readiness Summary

| Component | Status | Notes |
|-----------|--------|-------|
| `swarmsense_model_stub.c` | **BOARD-READY** | Returns synthetic inference; builds and runs on ESP32-S3 |
| `swarmsense_model.h` / `include/` | **BOARD-READY** | Stable API, can be used for integration testing |
| `esp32_model_config.yaml` | **BOARD-READY** | Valid config, but no real models to use it |
| `model_data_int8/` (empty) | **REQUIRES_TENSORFLOW** | No model files; needs Windows + TensorFlow to generate |
| `int8_export.py` | **REQUIRES_TENSORFLOW** | Skeleton code; real conversion needs TensorFlow |
| `model_export_cli.py` | **REQUIRES_TENSORFLOW** | CLI scaffold; placeholder files written |
| ESP-DL route | **FUTURE** | Research complete; no active implementation |
| `CMakeLists.txt` | **SKELETON** | Stub only; no model selection, no real model loading |
| Partition CSVs | **BOARD-READY** | Valid ESP-IDF partition tables |

### Priority Path to Real INT8 Models

1. **Now (Windows):** Generate INT8 models on Windows with TensorFlow:
   ```bash
   cd swarm_sense/export
   python model_export_cli.py --model cnn1d_small --quantization int8 --out ./output
   python model_export_cli.py --model cnn1d_tiny --quantization int8 --out ./output
   python model_export_cli.py --model dscnn_v2_small --quantization int8 --out ./output
   python model_export_cli.py --model dscnn_v2_tiny --quantization int8 --out ./output
   ```

2. **Copy files to:** `firmware/esp32s3_swarmsense/components/swarmsense_model/model_data_int8/`

3. **Extend CMakeLists.txt** to support model selection and real model loading via `model_data.c`

4. **Replace swarmsense_model_stub.c** with TFLM-based implementation using `TfLiteModel` initialization
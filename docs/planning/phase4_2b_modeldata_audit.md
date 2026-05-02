# Phase 4.2b Model Data Audit

## 1. .venv-tflite Availability

**Status: AVAILABLE**

```
/home/appuser/AutoRole/.venv-tflite/bin/python3 -> python (symlink exists)
```

## 2. Export Configs in swarm_sense/export/model/configs/

| File | Architecture | Input Shape | Classes | Quantization |
|------|-------------|-------------|---------|--------------|
| `dscnn_v2_random.yaml` | ds_cnn_v2 | [128, 9] | 8 | float32 |
| `cnn1d_random.yaml` | cnn1d | [128, 9] | 8 | float32 |
| `mlp_random.yaml` | mlp | [128, 9] | 8 | float32 |
| `dscnn_random.yaml` | ds_cnn | [128, 9] | 8 | float32 |
| `dscnn_tiny.yaml` | ds_cnn | [128, 9] | 6 | float32 |
| `dscnn_mhealth_tiny.yaml` | ds_cnn | [128, 9] | 6 | float32 |

All configs use `float32` quantization and random weights. No `.tflite` files are present in this directory.

## 3. Current Committed model_data Architecture

**Firmware path:** `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/`

**Status: STILL sine_hello_world**

The committed `model_data.cc` / `metadata.json` contains the **sine_hello_world** model (a minimal 20-parameter FC layer + softmax for sine prediction, 1 class, window_size=1, in_channels=1, arena_bytes=2048).

This is the same "hello world" TFLM model used in earlier phases. It is NOT a HAR model.

## 4. DS-CNN v2 TFLite / C Array Status

**No DS-CNN v2 tflite or C array is currently committed to firmware.**

Existing `.tflite` files found in artifacts (older phases):
- `/home/appuser/AutoRole/artifacts/phase4_1/phase4_0/models/dscnn_v2_random.tflite` (exists in phase4_1 artifacts)
- `/home/appuser/AutoRole/artifacts/phase4_0/models/phase4_0/models/dscnn_random.tflite` (phase4_0 ds_cnn, not v2)

No corresponding `model_data.cc` for DS-CNN v2 exists in the firmware directory. The export configs have `dscnn_v2_random.yaml` ready, but conversion to `.tflite` and C array has not been done for phase4_2b.

## 5. CNN1D TFLite / C Array Status

**No CNN1D tflite or C array is currently committed to firmware.**

Existing `.tflite` in artifacts:
- `/home/appuser/AutoRole/artifacts/phase4_0/models/phase4_0/models/cnn1d_random.tflite` (in phase4_0 artifacts)

No corresponding `model_data.cc` for CNN1D exists in the firmware directory.

## 6. MLP Status

**No MLP tflite or C array is currently committed to firmware.**

Existing `.tflite` in artifacts:
- `/home/appuser/AutoRole/artifacts/phase4_0/models/phase4_0/models/mlp_random.tflite` (in phase4_0 artifacts)

From `model_defs.py`, MLP architecture: `Flatten -> Dense(64, ReLU) -> Dense(num_classes)`. Parameter count ~74K for input_shape=(128,9), num_classes=8. The metadata.json reports 148,358 params (likely includes BatchNorm if present, but current build uses simple Dense layers only).

## 7. model_defs.py Architectures

### build_dscnn_v2 (lines 155-217)
```
Input: (batch, 128, 9)
Reshape -> (batch, 128, 9, 1)
DWConv2D(3x3) -> BN -> ReLU -> PointConv2D(32, 1x1) -> BN -> ReLU
DWConv2D(3x3) -> BN -> ReLU -> PointConv2D(64, 1x1) -> BN -> ReLU
GlobalAveragePooling2D -> Dense(num_classes, softmax)
Params: ~10-15K
```

### build_cnn1d (lines 106-147)
```
Input: (batch, 128, 9)
Conv1D(16, kernel=7, ReLU, same) -> (batch, 128, 16)
Conv1D(32, kernel=5, ReLU, same) -> (batch, 128, 32)
GlobalAveragePooling1D -> Dense(num_classes)
Params: ~17K
```

### build_mlp (lines 73-103)
```
Input: (batch, 128, 9)
Flatten -> Dense(64, ReLU) -> Dense(num_classes)
Params: ~74K (128*9=1152 -> 64 -> num_classes)
```

## 8. sine_hello_world Firmware References

The `sine_hello_world` model is still referenced in firmware:

- `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/metadata.json`:
  - Entry for `sine_hello_world` (num_params=20, num_classes=1, window_size=1, in_channels=1, arena_bytes=2048)
  - `"first_smoke_model": "sine_hello_world"` in the profiler section

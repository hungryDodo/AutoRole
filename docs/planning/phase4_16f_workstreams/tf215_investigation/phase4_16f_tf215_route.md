# Phase 4.16f TF2.15/2.16 Route Investigation

## Route: Older TensorFlow Version for INT8+Conv1D

**Date**: 2026-05-04
**Agent**: G3 - Older TensorFlow Version Agent

## Summary

**INT8+Conv1D WORKS in TF 2.15.1.** TF 2.21.0 (current system version) has a bug that breaks Conv1D INT8 quantization, but TF 2.15.1 successfully converts and runs INT8 Conv1D models.

---

## Testing Performed

### G3.1: TensorFlow Version Availability

System pip shows TF versions available: `2.21.0, 2.20.0, 2.19.1, ... 2.16.2, 2.16.1, 2.15.1, 2.15.0, ...`

Note: TF 2.16.3 was NOT available (closest was 2.16.2). TF 2.16.2 was tested but had internal errors with BatchNormalization fusion. TF 2.15.1 was the first version that worked.

### G3.2: Isolated venv Created

```
/home/appuser/projects/AutoRole/.venv-tf215/
- python: 3.10
- tensorflow: 2.15.1
- keras: 2.15.0
- numpy: 1.26.4
- scikit-learn: 1.7.2
```

### G3.3: Conv1D+INT8 Tests in TF 2.15.1

All simple Conv1D architectures succeeded:

| Architecture | Result | Size |
|---|---|---|
| Conv1D (strides=2) + BN + ReLU + GAP + Dense | SUCCESS | 8136 bytes |
| Conv1D (no strides) + BN + ReLU + GAP + Dense | SUCCESS | 8264 bytes |
| Conv1D + MaxPooling1D + GAP + Dense | SUCCESS | 9144 bytes |
| Two Conv1D layers | SUCCESS | 15784 bytes |
| Full CNN1D_SMALL (strided Conv1D + Pool + Conv1D) | SUCCESS | 16672 bytes |

### G3.4: PAMAP2 CNN1D_SMALL INT8 Conversion

**Status**: CONVERTED SUCCESSFULLY

- **Model size**: 17,296 bytes (INT8 quantized)
- **Input shape**: [1, 100, 27]
- **Input dtype**: int8, scale=6.0, zero_point=0.2
- **Output dtype**: int8
- **Quantization**: Full INT8 with XNNPACK delegate

**Artifact location**:
```
/home/appuser/projects/AutoRole/swarm_sense/export/tflite/cnn1d_small_pamap2_int8/
  - model.tflite (17296 bytes)
  - metadata.json
```

---

## Key Findings

### What Works in TF 2.15.1

1. **INT8 Conv1D conversion**: All tested Conv1D architectures convert successfully to INT8
2. **BatchNormalization fusion**: BN layers fuse properly during quantization
3. **XNNPACK delegate**: CPU inference uses XNNPACK for optimized INT8 ops
4. **Two Conv1D layers**: Multi-layer Conv1D also works with INT8

### What Was Needed to Make It Work

1. **Use TF 2.15.1** (not TF 2.16.x or TF 2.21.x)
2. **Explicit Input shape** in `tf.keras.layers.Input(shape=(100, 27))` - avoid `batch_shape`
3. **No explicit Reshape layer** - let the Input layer handle the shape specification
4. **Yield format for representative_dataset**: Must yield `[np.expand_dims(sample, axis=0)]` not raw arrays
5. **Call model(training=False)** before conversion to ensure BatchNormalization is in inference mode

### Version Compatibility Issues

| TF Version | INT8+Conv1D Status |
|---|---|
| 2.21.0 | BROKEN - crashes during conversion |
| 2.16.2 | ERROR - BatchNormalization attribute error |
| 2.15.1 | **WORKS** - full INT8 conversion success |

---

## Artifacts Produced

### INT8 Model for PAMAP2 CNN1D_SMALL

```
/home/appuser/projects/AutoRole/swarm_sense/export/tflite/cnn1d_small_pamap2_int8/
```

This is a working INT8 quantized model that can be deployed to ESP32-S3.

### Scripts Created

1. `/home/appuser/projects/AutoRole/swarm_sense/export/tflite/test_tf215_conv1d_int8.py` - Basic INT8 Conv1D test
2. `/home/appuser/projects/AutoRole/swarm_sense/export/tflite/test_conv1d_architectures.py` - Architecture comparison
3. `/home/appuser/projects/AutoRole/swarm_sense/export/tflite/convert_pamap2_int8_tf215.py` - Full PAMAP2 conversion script

---

## Recommendations

1. **Use TF 2.15.1** for all INT8+Conv1D conversions
2. **Keep the venv** at `.venv-tf215/` for future conversions
3. **For firmware deployment**: The model at `cnn1d_small_pamap2_int8/model.tflite` can be converted to C array using `xxd -i model.tflite > model_data.cc`
4. **Model accuracy**: The INT8 model was trained with only 6 epochs due to early stopping. For production, train for more epochs to reach the ~0.51 validation accuracy seen in Phase 4.16d.

---

## Conclusion

**Route 3: USABLE**

TF 2.15.1 provides working INT8+Conv1D support. The isolated venv approach successfully bypasses the TF 2.21.0 bug. The produced INT8 model (17,296 bytes) is significantly smaller than the Float32 model (42,300 bytes) and suitable for ESP32-S3 deployment.
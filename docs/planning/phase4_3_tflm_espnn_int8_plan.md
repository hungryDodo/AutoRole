# Phase 4.3: TFLM + ESP-NN INT8 Export Route Plan

**Date**: 2026/05/02
**Status**: INT8 pipeline implemented; artifacts generated; awaiting Windows board profiling
**Preceding Phase**: Phase 4.2c — CNN1D small FP32 board-proven; DS-CNN v2 FP32 RAM-blocked

---

## 1. Current TFLM Route State (Phase 4.2c Results)

### Board-Proven Model
| Model | invoke_us | Arena | Peak Tensor | Binary | Status |
|-------|-----------|-------|-------------|--------|--------|
| CNN1D small FP32 | 86,606 | 64 KB | ~16 KB | ~987 KB | **BOARD-PROVEN** |

### RAM-Blocked Model
| Model | invoke_us | Arena | Peak Tensor | Binary | Status |
|-------|-----------|-------|-------------|--------|--------|
| DS-CNN v2 small FP32 | N/A | 64/128/192 KB all fail | ~295 KB | ~980 KB | **RAM-blocked** |

### Root Cause
DS-CNN v2 small FP32 peak tensor (~295 KB) exceeds ESP32-S3 internal DRAM (~284 KB).
Parameter count (~3,284) is irrelevant — tensor activation memory is the bottleneck.

---

## 2. Why INT8-First Is Required

FP32 is not viable for production MCU HAR deployment on ESP32-S3:

| Model | Params | FP32 Peak | INT8 Peak | FP32 Result | INT8 Expected |
|-------|--------|-----------|-----------|-------------|---------------|
| DS-CNN v2 small | 3,284 | ~295 KB | ~74 KB | RAM-blocked | Fits in 64-128 KB |
| DS-CNN v2 tiny | ~3,284 | ~295 KB | ~74 KB | RAM-blocked | Fits in 64-128 KB |
| CNN1D small | 3,880 | ~16 KB | ~4 KB | Board-proven | Fits in 16-32 KB |
| CNN1D tiny | ~3,880 | ~16 KB | ~4 KB | Fits | Fits in 16-32 KB |

**DS-CNN v2 INT8 provides ~4× memory reduction**:
- Intermediate tensors: float32 (4B) → int8 (1B)
- Estimated peak: ~295 KB → ~74 KB
- DS-CNN v2 small INT8 arena requirement: ~74-90 KB (vs FP32 blocked at >295 KB)

---

## 3. INT8 Export Pipeline Design

### Implementation (`swarm_sense/export/model/export_tflite.py`)

```python
# INT8 conversion path (using concrete function to avoid SavedModel reshape issues)
@tf.function
def inference_fn(x):
    return model(x)

concrete_func = inference_fn.get_concrete_function(
    tf.TensorSpec(shape=(1, *input_shape), dtype=tf.float32, name='input')
)

converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = lambda: make_representative_dataset(input_shape)
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
```

### Why `from_concrete_functions` Instead of `from_keras_model`
`from_keras_model()` for INT8 uses a SavedModel intermediate path that fails with:
- **DS-CNN v2**: `reshape.cc:94` element mismatch (1152 vs 147456) — Reshape 3D→4D mishandled
- **CNN1D**: `conv.cc:345` expects 4D input, gets 3D — Conv1D treated as Conv2D

Concrete function approach preserves correct tensor shapes through conversion.

### Representative Dataset
- **Type**: Synthetic random floats in [0, 1], 100 samples
- **Shape**: `(1, 128, 9)` — batch=1, HAR window=128, channels=9
- **Note**: For production accuracy, replace with real sensor data from target domain
- **Calibration**: Per-tensor quantization (not per-channel)

### Quantization Parameters
All INT8 models share the same input quantization:
- Input scale: `0.0039215` (= 1/255)
- Input zero point: `-128`

Output scales vary per model (extracted via TF Lite Interpreter):
| Model | Output Scale | Output Zero Point |
|-------|--------------|-------------------|
| DS-CNN v2 small/tiny | 0.0039063 | -128 |
| CNN1D small | 0.0007152 | 39 |
| CNN1D tiny | 0.0005357 | 80 |

---

## 4. Model Variants to Generate

### Primary Targets (This Phase — INT8 Generated)

| Model | TFLite File | Size | FP32 Size | Compression |
|-------|-------------|------|-----------|-------------|
| `dscnn_v2_small_int8` | `phase4_3/models/dscnn_v2_small_int8.tflite` | 10,776 B | 16,864 B | 64% |
| `dscnn_v2_tiny_int8` | `phase4_3/models/dscnn_v2_tiny_int8.tflite` | 10,848 B | ~16,864 B | 64% |
| `cnn1d_small_int8` | `phase4_3/models/cnn1d_small_int8.tflite` | 9,024 B | 19,564 B | 46% |
| `cnn1d_tiny_int8` | `phase4_3/models/cnn1d_tiny_int8.tflite` | 9,040 B | ~19,564 B | 46% |

### Secondary Targets (Future Phases)
| Model | Notes |
|-------|-------|
| `dscnn_v2_tiny_fp32` | Verify tiny variant was actually regenerated with reduced channels |
| `mlp_small_int8` | Deprioritized; MLP has same peak tensor issue as DS-CNN |
| `cnn1d_medium_int8` | Architecture exploration for accuracy/latency tradeoff |

---

## 5. Expected Memory Reduction

| Model | FP32 Peak Tensor | INT8 Peak Tensor | Reduction | Arena (INT8 est.) |
|-------|-----------------|------------------|-----------|-------------------|
| DS-CNN v2 small | ~295 KB | ~74 KB | **4×** | 64-128 KB |
| DS-CNN v2 tiny | ~295 KB | ~74 KB | **4×** | 64-128 KB |
| CNN1D small | ~16 KB | ~4 KB | **4×** | 16-32 KB |
| CNN1D tiny | ~16 KB | ~4 KB | **4×** | 16-32 KB |

**DS-CNN v2 small INT8 should pass the 284 KB DRAM pre-filter**, unlike FP32 which failed at all arena sizes.

---

## 6. Firmware Changes Required

### Arena Sizing
- FP32 CNN1D small: 64 KB arena sufficient (board-proven)
- INT8 DS-CNN v2 small: Start at 64 KB, increase to 128 KB if `tensor_alloc_failed`
- INT8 CNN1D small: Can reduce to 16-32 KB (but 64 KB is safe margin)

### Op Resolver for INT8
TFLM `MicroMutableOpResolver` must include INT8-compatible ops:
- `Conv2D`, `DepthwiseConv2D`, `FullyConnected` — INT8 variants via ESP-NN
- `Softmax` — always float32 internally in TFLM
- `Reshape`, `Transpose`, `Concatenation` — type-agnostic

Verify ESP-NN delegate supports INT8 on ESP32-S3:
```cpp
// TfLiteEspressifNNDelegateOptions (check INT8 flag)
TfLiteEspressifNNDelegateOptions nn_options = {
    .int8 = true,  // Enable INT8 kernels
    // ...
};
```

### Quantization/Deuantization Helpers
```c
// Quantize float sensor sample to int8 for model input
int8_t quantize_sensor(float sample, float scale, int8_t zp) {
    return (int8_t)roundf(sample / scale) + zp;
}

// Dequantize int8 model output to float before softmax
float dequantize_output(int8_t q, float scale, int8_t zp) {
    return scale * (q - zp);
}
```

### Input Preprocessing
Sensor data (typically float in [0, 1] or normalized [-1, 1]) must be quantized:
```c
// Raw sensor → quantized input
float normalized = raw_sample / 32768.0f;  // Example for 16-bit ADC
int8_t quantized = quantize_sensor(normalized, INPUT_SCALE, INPUT_ZP);
```

---

## 7. Board Candidates for Next Windows Profiling

### Priority 1: DS-CNN v2 small INT8
- **Why**: Primary target; FP32 blocked by RAM, INT8 should pass
- **Expectation**: ~74 KB peak tensor, fits in 64-128 KB arena
- **First arena to try**: 64 KB

### Priority 2: DS-CNN v2 tiny INT8
- **Why**: Reduced channels should use less memory than small
- **Note**: Phase 4.2b analysis showed tiny and small had identical peak tensors — verify INT8 actually shows reduction

### Priority 3: CNN1D small INT8
- **Why**: Verify INT8 works on known-working architecture
- **Expectation**: Should work with smaller arena than FP32 (16-32 KB vs 64 KB)

### Priority 4: CNN1D tiny INT8
- **Why**: Smoke test for minimal-footprint INT8 pipeline

### Run Order
1. CNN1D small INT8 (known-good architecture, verify INT8 pipeline)
2. DS-CNN v2 small INT8 (primary target)
3. DS-CNN v2 tiny INT8
4. CNN1D tiny INT8

---

## 8. Blockers and Risks

| Blocker/Risk | Severity | Mitigation |
|--------------|----------|------------|
| DS-CNN v2 INT8 not board-profiled | **HIGH** | Ship artifacts to Windows immediately |
| ESP-NN INT8 kernel support on ESP32-S3 unverified | **HIGH** | Check esp-nn source; may fall back to reference kernels |
| `dscnn_v2_tiny` has same peak as `dscnn_v2_small` in FP32 | **MEDIUM** | Verify INT8 actually has reduced channels; if not, regenerate |
| Softmax must run float32 even for INT8 models | **MEDIUM** | TFLM handles this; arena sizing must include float intermediates |
| Binary partition ~2% free with 20-op resolver | **LOW** | Prune unused ops or resize partition |
| Synthetic weights — no real accuracy measurement | **LOW** | Production requires retraining on real HAR data |

---

## 9. Firmware Integration Checklist

- [ ] Copy INT8 `.tflite` files to `swarmsense_model_profiler/model_data/`
- [ ] Update `CMakeLists.txt` model selection for INT8 variants
- [ ] Set arena to 64 KB for DS-CNN v2 INT8, 32 KB for CNN1D INT8
- [ ] Verify ESP-NN delegate flags for INT8 support
- [ ] Add quantization/dequantization helpers to profiler
- [ ] Test with random input (verify no crash/tensor_alloc_failed)
- [ ] Profile invoke_us for each INT8 variant

---

## 10. Open Questions

1. Does ESP-NN delegate on ESP32-S3 support INT8 Conv2D/DepthwiseConv2D?
2. Is `TfLiteEspressifNNDelegate` configured with `int8 = true` in the current profiler?
3. Does DS-CNN v2 tiny actually have reduced channels (vs small)?
4. What is the real-world accuracy of these random-weight models?

---

## 11. Artifact Inventory

```
artifacts/phase4_3/models/
  cnn1d_small_int8.tflite           # 9,024 bytes
  cnn1d_small_int8_meta.json        # scale=0.0039215, zp=-128 / out_scale=0.0007152, zp=39
  cnn1d_tiny_int8.tflite            # 9,040 bytes
  cnn1d_tiny_int8_meta.json         # scale=0.0039215, zp=-128 / out_scale=0.0005357, zp=80
  dscnn_v2_small_int8.tflite        # 10,776 bytes
  dscnn_v2_small_int8_meta.json     # scale=0.0039215, zp=-128 / out_scale=0.0039063, zp=-128
  dscnn_v2_tiny_int8.tflite         # 10,848 bytes
  dscnn_v2_tiny_int8_meta.json      # scale=0.0039215, zp=-128 / out_scale=0.0039063, zp=-128
```

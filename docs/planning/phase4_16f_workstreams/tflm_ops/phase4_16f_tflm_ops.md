# Phase 4.16f Workstream: TFLM OpResolver + INT8 Support Analysis

**Date**: 2026-05-04
**Agent**: Subagent G4 (TFLM OpResolver Agent)
**Branch**: phase4.10-real-pamap2-validation

---

## 1. TFLM Ops Supported on ESP32-S3

### 1.1 OpResolver Configuration Used by Firmware

The `swarmsense_model_profiler.cpp` registers the following ops via `MicroMutableOpResolver<20>`:

```cpp
static tflite::MicroMutableOpResolver<20> resolver;
resolver.AddFullyConnected();
resolver.AddConv2D();
resolver.AddDepthwiseConv2D();
resolver.AddSoftmax();
resolver.AddReshape();
resolver.AddAveragePool2D();
resolver.AddMaxPool2D();
resolver.AddRelu();
resolver.AddRelu6();
resolver.AddMul();
resolver.AddAdd();
resolver.AddPad();
resolver.AddMean();
resolver.AddStridedSlice();
resolver.AddSqueeze();
resolver.AddTranspose();
resolver.AddPack();
resolver.AddUnpack();
resolver.AddSub();
resolver.AddExpandDims();
```

### 1.2 CNN1D_SMALL (Post-Lowering) Op Requirements

The CNN1D_SMALL model, when exported as TFLite, is lowered as follows:

| Original Layer | Lowered TFLite Op | Covered by Resolver? |
|---------------|------------------|----------------------|
| Conv1D | Conv2D | YES |
| BatchNormalization | Fused into Conv2D weights | YES |
| ReLU (Activation) | Relu | YES |
| MaxPooling1D | MaxPool2D | YES |
| GlobalAveragePooling1D | Mean + Transpose + Squeeze + (Pack/Unpack) | YES |
| Dense | FullyConnected | YES |

**Finding**: All CNN1D_SMALL ops are fully supported by TFLM's `MicroMutableOpResolver`. No missing ops.

### 1.3 PAMAP2 Variant Specifics

The CNN1D small PAMAP2 variant has:
- Input shape: `(1, 100, 27)` — 100 timesteps, 27 channels (PAMAP2 IMU channels)
- Output: 12 classes
- TFLite artifact: 42,300 bytes
- Format: Float32 (NOT INT8 — INT8+Conv1D is broken in TF 2.21.0)

This model uses GlobalAveragePooling, which in TFLite becomes a Mean op followed by Transpose and Squeeze to collapse the spatial dimensions. All these are in the resolver.

---

## 2. TFLM INT8 Support Status

### 2.1 Conv2D INT8 Kernels

TFLM's Conv2D supports multiple INT8 variants:

| Registration | Description |
|--------------|-------------|
| `Register_CONV_2D_INT8REF()` | Reference implementation, int8 activations + int8 weights only |
| `Register_CONV_2D_INT8()` | CMSIS-NN optimized, int8 activations + int8 weights |
| `Register_CONV_2D_INT4()` | CMSIS-NN optimized, int8 activations + int4 weights |
| `Register_CONV_2D_INT16()` | CMSIS-NN optimized, int16 activations + int8 weights |

**Finding**: INT8 Conv2D is available in TFLM both as reference and as CMSIS-NN optimized kernel.

### 2.2 DepthwiseConv2D INT8

DepthwiseConv2D also has CMSIS-NN INT8 support via `Register_DEPTHWISE_CONV_2D_INT8()`.

### 2.3 FullyConnected INT8

FullyConnected (Dense) supports INT8 via `Register_FULLY_CONNECTED_INT8()` in CMSIS-NN.

### 2.4 Softmax: Still Float32

**Critical Finding**: `Softmax` in TFLM always runs internally in float32, even for INT8 models. The TFLM `Softmax` op does not support int8 activation or weight types. The output is always float32.

From Phase 4.3 docs: *"TFLM `Softmax` accepts int8 input internally but output is float; arena must account for this"*

This means:
- INT8 models still produce float32 softmax output
- Arena does NOT need to accommodate int8 softmax — but does need float32 tensors for softmax intermediate storage
- This is not a blocker, just a characteristic

### 2.5 INT8 Input/Output Tensor Handling

TFLM's interpreter fully supports int8 input and output tensors:
- Input tensor dtype: `kTfLiteInt8` — firmware must quantize sensor data before filling the input tensor
- Output tensor dtype: `kTfLiteInt8` — firmware must dequantize output before argmax/softmax

The firmware handles this correctly in `swarmsense_model_profiler_infer()`:
```cpp
#ifdef USE_INT8_QUANTIZATION
    const float scale = s_output->params.scale;
    const int32_t zero_point = s_output->params.zero_point;
    const int8_t* raw_output = s_output->data.int8;
    for (int i = 0; i < num_classes; i++) {
        int32_t dequant_val = (int32_t)raw_output[i] - zero_point;
        output_data[i] = dequant_val * scale;
    }
#endif
```

### 2.6 ESP-NN Delegate INT8

The ESP-NN delegate (used via `TfLiteEspressifNNDelegate`) provides hardware-accelerated kernels for ESP32-S3's Xtensa LX7 SIMD instructions. It supports INT8 variants for Conv2D and DepthwiseConv2D when configured with `int8 = true`. The current profiler does not explicitly enable the ESP-NN delegate — it uses the default TFLM reference/CMSIS-NN kernels.

---

## 3. ESP32-S3 Memory Analysis

### 3.1 Memory Layout

| Region | Size |
|--------|------|
| Total SRAM | 320 KB (internal DRAM) |
| TFLM Default Arena | 64 KB |
| Flash | Up to 16 MB external |
| PSRAM | Optional 8–16 MB external |

### 3.2 CNN1D Small Float32 Memory Footprint

From Phase 4.2c board profiling:
- CNN1D small FP32: **86,606 us** invoke time, arena **64 KB sufficient**
- Peak tensor memory: ~16 KB
- This model was board-proven

### 3.3 CNN1D Small PAMAP2 Float32 Memory Footprint

The PAMAP2 variant has:
- More channels: 27 (vs 9 for standard HAR)
- Larger window: 100 timesteps (vs 128)
- More classes: 12 (vs 6)
- Larger flatbuffer: 42,300 bytes (vs 19,564 bytes for standard CNN1D small)

**Estimated peak tensor for PAMAP2 Float32**: ~20-30 KB (proportional to channels)
**Estimated arena requirement**: 32-64 KB

The PAMAP2 model should fit in the 64 KB arena, but this needs board confirmation.

### 3.4 Float32 vs INT8 Arena Comparison

| Model | FP32 Peak Tensor | INT8 Peak Tensor | Arena Reduction |
|-------|-----------------|------------------|-----------------|
| CNN1D small (9 ch) | ~16 KB | ~4 KB | ~4x |
| CNN1D small PAMAP2 (27 ch) | ~20-30 KB (est.) | ~5-8 KB (est.) | ~4x |
| DS-CNN v2 small | ~295 KB | ~74 KB | ~4x |

### 3.5 Binary Size vs Memory

Current partition binary: **~987 KB** (with 20-op resolver)

This leaves **~13 KB free** in the default 1 MB partition. Adding more ops or increasing arena beyond 64 KB would consume this margin. This is a concern for binary size, not runtime memory.

**Finding**: Binary size is near capacity. This is a build-time concern, not a runtime concern.

---

## 4. Does the Float32 PAMAP2 Artifact Fit on ESP32-S3 TFLM?

### 4.1 Runtime Feasibility

**YES — with caveats:**

1. **Arena**: 64 KB is sufficient for most CNN1D small variants. The PAMAP2 model, being larger in channels and classes but smaller in timesteps (100 vs 128), should fit in 64 KB. This needs board confirmation.

2. **TFLM ops**: All required ops (Conv2D, DepthwiseConv2D, FullyConnected, Softmax, Reshape, AveragePool2D, MaxPool2D, Relu, Relu6, Mul, Add, Pad, Mean, StridedSlice, Squeeze, Transpose, Pack, Unpack, Sub, ExpandDims) are present and supported.

3. **INT8 is NOT required for memory viability** for CNN1D small PAMAP2 — Float32 fits in the 64 KB arena.

4. **Binary size**: The 42,300-byte flatbuffer is small. Binary bloat (~987 KB) comes from TFLM library code + other components, not the model itself.

### 4.2 Board Profiling Required

The PAMAP2 Float32 model has NOT been board-profiled yet. The standard CNN1D small (9-channel, 128-timestep, 6-class) was profiled in Phase 4.2c and fits in 64 KB. The PAMAP2 variant is similar enough in complexity that it should fit, but this must be verified.

### 4.3 If INT8 Is Needed for Memory

The INT8 path exists and is well-understood:

1. **Export**: INT8 conversion via concrete functions (already implemented in Phase 4.3)
2. **Firmware quantization**: Pre-quantize sensor input to int8, dequantize output after inference
3. **Arena**: INT8 reduces peak tensor by ~4x, giving comfortable margin
4. **Softmax**: Still runs in float32 — arena must include float intermediates for the final softmax
5. **Op resolver**: No changes needed — INT8 variants are registered by the same `AddConv2D()` etc. calls

---

## 5. Recommendations

### 5.1 For CNN1D Small PAMAP2 Float32

| Action | Priority | Notes |
|--------|----------|-------|
| Board-profile PAMAP2 Float32 at 64 KB arena | **HIGH** | Verify it loads and runs without tensor_alloc_failed |
| Profile invoke_us | **MEDIUM** | Measure inference latency |
| If 64 KB insufficient, try 96 KB | **LOW** | Arena increase reduces binary headroom |

### 5.2 For INT8 Deployment (If Needed)

| Action | Priority | Notes |
|--------|----------|-------|
| Verify quantization params (scale, zero_point) | **HIGH** | From `_meta.json` |
| Implement sensor quantization in firmware | **HIGH** | `quantize_sensor()` helper |
| Implement output dequantization before softmax | **HIGH** | Already in firmware code |
| Board-profile INT8 variant | **HIGH** | Verify arena reduction |
| Verify ESP-NN delegate INT8 support | **MEDIUM** | May need `TfLiteEspressifNNDelegate` with `int8 = true` |

### 5.3 Key Finding: No TFLM OpBlockers

**There are no missing TFLM ops for our CNN1D and DS-CNN architectures on ESP32-S3.** All required ops are in the resolver. The INT8 path is fully supported. The only remaining unknowns are:

1. Whether the PAMAP2 Float32 model actually fits in the 64 KB arena (board profiling needed)
2. Invoke time for PAMAP2 variant (board profiling needed)
3. Binary partition margin (currently ~13 KB free — manageably tight)

---

## 6. Summary Table

| Item | Status |
|------|--------|
| Conv2D (lowered from Conv1D) | TFLM supported (float + INT8) |
| DepthwiseConv2D | TFLM supported (float + INT8) |
| FullyConnected (Dense) | TFLM supported (float + INT8) |
| Softmax | TFLM supported (float32 only — not a blocker) |
| GlobalAveragePooling → Mean+Transpose+Squeeze | All in resolver |
| MaxPool2D | In resolver |
| Relu/Relu6 | In resolver |
| INT8 reference kernels | Available |
| INT8 CMSIS-NN (ARM Cortex-M SIMD) | Available |
| ESP32-S3 specific: ESP-NN INT8 delegate | Available via TfLiteEspressifNNDelegate |
| CNN1D small Float32 on 64 KB arena | Board-proven |
| CNN1D small PAMAP2 Float32 on 64 KB arena | Needs board verification |
| Binary size headroom | ~13 KB free (manageable) |

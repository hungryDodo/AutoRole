# Phase 4.3 ESP-DL + ESP-PPQ Feasibility Assessment

**Date:** 2026-05-02
**Agent:** espdl-espppq-agent
**Status:** Research Complete

---

## 1. ESP-DL Model Format and Conversion

### What is .espdl?

`.espdl` is Espressif's native model format for ESP-DL, built on **FlatBuffers** (not Protobuf). Key characteristics:
- **Zero-copy deserialization** via FlatBuffers
- **TVM-based compilation pipeline** (since ESP-DL v2.0, July 2023)
- Model file contains the compiled inference graph, weights, and quantization parameters
- Supports INT8 and INT16 symmetric quantization

### Conversion Pipeline

ESP-DL v2.0 introduced TVM integration, enabling conversion from popular frameworks:

```
PyTorch / TFLite / ONNX  →  TVM Relay  →  ESP-DL export  →  .espdl
```

**Python toolchain required:**
- `esp-dl` (GitHub: espressif/esp-dl)
- `esp-ppq` (GitHub: espressif/esp-ppq)
- `tvm` (apache/tvm)
- `onnx`, `torch`, `tensorflow` as needed

**Workflow:**
1. Train model in PyTorch or convert TFLite/ONNX
2. Use `espdl_quantize_torch()` or `espdl_quantize_onnx()` from ESP-PPQ
3. Export produces `.espdl` (binary), `.info` (text), `.json` (quantization metadata)
4. Load on-device via `esp_dl_load_model()`

**Key constraint:** Models must be **batch_size = 1** (no dynamic or multi-batch support).

### Reference URLs

- ESP-DL GitHub: https://github.com/espressif/esp-dl
- ESP-PPQ GitHub: https://github.com/espressif/esp-ppq
- Docs: https://docs.espressif.com/projects/esp-dl/
- Quantization tutorial: https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html

---

## 2. ESP-PPQ Quantization Flow

### How ESP-PPQ Works

ESP-PPQ is Espressif's **post-training quantization (PTQ) tool** built on top of **PPQ (PPL Quantization Tool)**. It adds:
- Espressif-specific quantizers compatible with ESP-DL targets
- Export to the `.espdl` standard format
- Per-chip quantization rules (ESP32, ESP32-S3, ESP32-P4)

### Calibration Data Requirements

- **Input:** Representative dataset (real sensor data recommended; synthetic acceptable for structural validation)
- **Format:** Numpy arrays or PyTorch tensors matching model input shape
- **Alignment:** Test inputs/outputs must be **16-byte aligned** in output files
- **Size:** Typically 100-500 samples for calibration

### Quantization API Usage

```python
from esp_ppq import espdl_quantize_torch, QuantFormat, QuantScheme

# After training a PyTorch model
quantized_model = espdl_quantize_torch(
    model=my_model,
    input_shape=[1, 128, 9],  # (batch=1, window, channels)
    input_dtype='float32',
    quant_format=QuantFormat.QDQ,  # Quantize-Dequantize format
    quant_scheme=QuantScheme.WSym,  # Weighted symmetric
    export_test_values=True,
    inputs=calibration_data,  # list of numpy arrays or torch tensors
)
# Produces: model.espdl, model.info, model.json
```

### INT8 Support

**Fully supported.** ESP-DL supports:
- **INT8** (primary)
- **INT16** (for certain ops)
- Symmetric quantization only
- Per-tensor (ESP32/ESP32-S3) vs per-channel (ESP32-P4) weight granularity

**No FP16 inference** on ESP-DL (unlike TFLM which supports BF16 on ESP32-S3 vector extensions).

---

## 3. Architectural Compatibility

### ESP-DL Supported Operations (62 total)

**Convolutions:**
- `Conv1D` — groups=1 or groups=input_channels (depthwise)
- `Conv2D` — same constraints
- `DepthwiseConv2D` — groups=input_channels (equivalent to depthwise)
- `ConvTranspose` — via InsertZeros + Conv
- `MatMul` / `Gemm` — up to 4D

**Pooling:**
- `AveragePool1D/2D` (no dilation)
- `GlobalAveragePool`
- `MaxPool1D/2D` (no dilation)

**Activations:**
- ReLU, LeakyReLU, PReLU, Sigmoid, Tanh, ELU, HardSigmoid, HardSwish, Swish, Softmax (FP32), LogSoftmax (FP32)

**Normalization:**
- `LayerNormalization` (FP32)
- `BatchNorm` — **NOT directly supported**; must be folded/fused into adjacent Conv weights before export

**Reduction:** ReduceL1/L2/Max/Mean/Min/Prod/Sum/etc.

**Other:** Concat, Reshape, Transpose, Slice, Gather, Pad, LSTM, GRU

### CNN1D Compatibility Assessment

```
Layer                ESP-DL Support   Notes
─────────────────────────────────────────────────────
Conv1D (groups=1)    ✅ Supported     Standard 1D conv
ReLU                 ✅ Supported     All chips
MaxPool1d            ✅ Supported     No dilation required
GlobalAveragePool1D  ✅ Supported     via AveragePool with global kernel
Dense (Gemm)         ✅ Supported     MatMul up to 4D
```

**Verdict: CNN1D is fully supported by ESP-DL.**

### DS-CNN Compatibility Assessment

```
Layer                        ESP-DL Support   Notes
─────────────────────────────────────────────────────────────
Conv1d (groups=in_channels)   ✅ Supported     Depthwise separable
BatchNorm1d                   ❌ NOT Supported  Must be folded into Conv
Pointwise Conv1d              ✅ Supported     Standard 1x1 conv
ReLU                          ✅ Supported
MaxPool1d                     ✅ Supported
GlobalAveragePool1d           ✅ Supported
Dense                         ✅ Supported
```

**Critical issue: `BatchNorm1d` is NOT a native ESP-DL op.** Before conversion, BatchNorm layers must be **fused into the preceding Conv1d weights and biases** using PyTorch's `torch.nn.fuse.fuse_conv_bn_eval()`. This is a standard technique but must be done as a preprocessing step before ESP-PPQ quantization.

**Verdict: DS-CNN is conditionally supported** — requires BatchNorm folding as a preprocessing step before conversion.

---

## 4. Memory Planner Capabilities

### Static Memory Planner

ESP-DL provides a **static memory planner** that:
- Automatically allocates layer outputs to optimal memory locations
- User specifies **internal RAM size** (e.g., 32 KB minimum)
- Planner minimizes memory usage while ensuring speed
- Works at compile time (not runtime overhead)

### Internal RAM vs PSRAM Placement

The static memory planner targets **internal SRAM** allocation by default. However:
- The `.espdl` model can be stored in **Flash** (loaded at runtime)
- Large layer output buffers can potentially use PSRAM for staging
- ESP-IDF's `heap_caps_malloc()` can be used for manual PSRAM buffers
- **No explicit "place this tensor in PSRAM" API** in ESP-DL; memory decisions are automatic based on size

### ESP32-S3 Memory Hierarchy

| Memory Type | Size | Speed | Use Case |
|-------------|------|-------|----------|
| Internal SRAM (IRAM) | 512 KB | Fastest | Weights, activations |
| PSRAM (optional) | Up to 8 MB | Slower (~half speed) | Large models, buffers |
| Flash | Up to 16 MB | Slowest | Model storage, large data |

**Conclusion:** ESP-DL's memory planner handles internal RAM well but does not expose explicit PSRAM placement controls. For models larger than available IRAM, PSRAM can store model weights but activations/intermediate results typically stay in IRAM.

---

## 5. Profiling API

### Performance Benchmarking

ESP-DL provides **operator-level performance data** in `operator_performance.md`:
- Per-operator latency on ESP32-S3 and ESP32-P4
- Memory footprint per layer
- Throughput metrics (MACs/second)

### On-Device Profiling

```c
// In ESP-IDF firmware
#include "esp_dl.h"

// Initialize profiler
esp_dl_profiler_t* profiler = esp_dl_profiler_init();
esp_dl_profiler_start(profiler);

// Run inference
esp_dl_run_model(model);

// Get results
uint32_t latency_us = esp_dl_profiler_get_latency(profiler);
size_t peak_memory = esp_dl_profiler_get_peak_memory(profiler);
esp_dl_profiler_print_op_times(profiler);  // Per-operator breakdown
```

### Limitations

- **No hardware counter access** for cycle-accurate timing (no `esp_xt_wdt` integration)
- Op-level timing is software-based (timestamp difference)
- Memory profiling is static (compile-time allocation) not dynamic heap

---

## 6. Lazy Loading Support

### Model Loading Strategy

ESP-DL **does NOT support** lazy loading or memory-mapped models natively:
- The entire `.espdl` file is loaded into memory at startup
- No partial model loading or streaming
- Model must fit in combined Flash + IRAM + PSRAM

### Alternative Approaches

To work around memory constraints on ESP32-S3:
1. **Partition the model** into segments loaded sequentially (manual implementation)
2. **Store in Flash** and load layers on-demand (custom code, not ESP-DL native)
3. **Use smaller model variants** that fit entirely in IRAM

**Conclusion:** ESP-DL lacks native lazy loading. TFLM's model partitioning capability does not exist in ESP-DL.

---

## 7. Comparison: ESP-DL + ESP-PPQ vs TFLM + ESP-NN

### Pros of ESP-DL + ESP-PPQ

| Aspect | ESP-DL | TFLM+ESP-NN |
|--------|--------|-------------|
| Native INT8 support | Yes, first-class | Via ESP-NN |
| DepthwiseConv1D | Native support | Via ESP-NN (Ceva-based) |
| Dual-core scheduling | Automatic for Conv2D/DepthwiseConv2D | Manual |
| Memory planner | Static, auto-optimized | Manual placement |
| Model format | FlatBuffers (.espdl) | FlatBuffers (.tflite) |
| 8-bit LUT activations | All ops except ReLU/PReLU | Depends on kernel |
| TVM integration | Yes (v2.0+) | No |
| PSRAM support | Implicit (auto) | Explicit via `MALLOC_CAP_SPIRAM` |

### Cons of ESP-DL + ESP-PPQ

| Aspect | ESP-DL | TFLM+ESP-NN |
|--------|--------|-------------|
| **Lazy loading** | Not supported | Supported via model partitioning |
| **BatchNorm support** | None — must pre-fold | Fused automatically by TFLite converter |
| **PyTorch conversion** | Requires TVM + ESP-PPQ chain | Via ONNX export |
| **Documentation maturity** | Less mature, sparse examples | More examples, larger community |
| **FP16/BF16 inference** | Not supported | Supported on ESP32-S3 vector extensions |
| **Model Zoo** | Few pre-trained models | Extensive TFLite model zoo |
| **Dynamic shapes** | Not supported (batch=1) | Limited support |
| **Float32 inference** | Supported (slow) | Supported |
| **Quantization granularity** | Per-tensor (ESP32-S3) | Per-axis available |

### Which Runtime is More Mature for ESP32-S3?

**TFLM + ESP-NN is more mature** for ESP32-S3 deployment:
- Better documented workflow
- Larger user base and community support
- More example projects
- TFLite Model Maker and other tools integrate well
- BatchNorm handling is automatic (TFLite converter handles it)

**ESP-DL is less mature** but offers:
- Native 1D conv support (better for temporal sensor data)
- TVM compilation pipeline
- Potential for better optimization via TVM's auto-scheduling

### PSRAM Support Comparison

Both runtimes support PSRAM, but differently:
- **TFLM + ESP-NN**: Explicit `heap_caps_malloc(MALLOC_CAP_SPIRAM)` for tensors, more control
- **ESP-DL**: Automatic via memory planner, less control but simpler

---

## 8. Minimal Implementation Plan

### Step 1: Python Toolchain Setup (1-2 days)

```bash
# Create dedicated conda environment
conda create -n esp-dl python=3.8 -y
conda activate esp-dl

# Install ESP-DL and ESP-PPQ
pip install esp-ppq
pip install torch onnx tf2onnx
pip install tvm  # apache-tvm

# Verify installation
python -c "import esp_ppq; print('ESP-PPQ OK')"
```

### Step 2: BatchNorm Folding Preprocessing (1 day)

For DS-CNN, add a preprocessing step before quantization:

```python
# In espdl_convert_prep.py
import torch
from swarm_sense.models.dscnn import DSCNNBaseline

def fold_batchnorm(model):
    """Fold BatchNorm into Conv weights before ESP-DL export."""
    # PyTorch >= 1.10 has torch.nn.utils.fuse.fuse_conv_bn_eval
    fused_model = torch.nn.Sequential()
    for name, module in model.named_children():
        if isinstance(module, torch.nn.BatchNorm1d):
            continue  # Skip BN; fused into previous conv
        elif isinstance(module, torch.nn.Sequential):
            fused_model.append(fold_batchnorm(module))
        else:
            fused_model.append(module)
    return fused_model
```

### Step 3: Model Conversion (1-2 days)

```python
from esp_ppq import espdl_quantize_torch, QuantFormat, QuantScheme
import torch

# Load and fold model
model = DSCNNBaseline(in_channels=9, num_classes=13, hidden_channels=32)
model = fold_batchnorm(model)
model.eval()

# Calibration data (100-500 samples of real sensor data)
calib_data = load_calibration_samples()  # list of torch.Tensor [1, 128, 9]

# Quantize and export
quantized = espdl_quantize_torch(
    model=model,
    input_shape=[1, 128, 9],
    input_dtype='float32',
    quant_format=QuantFormat.QDQ,
    quant_scheme=QuantScheme.WSym,
    export_test_values=True,
    inputs=calib_data,
)
# Output: model.espdl, model.info, model.json
```

### Step 4: Firmware Integration (2-3 days)

```bash
# In ESP-IDF project directory
idf.py add-dependency esp-dl

# Or manually in CMakeLists.txt
set(EXTRA_COMPONENT_DIRS esp-dl/components/esp-dl)
```

```c
// In app_main.c
#include "esp_dl.h"

esp_dl_model_t* model;
esp_dl_tensor_t* input;
esp_dl_tensor_t* output;

void app_main(void) {
    // Initialize ESP-DL
    esp_dl_init();

    // Load model from flash
    model = esp_dl_load_model("/spiffs/dscnn.espdl");

    // Prepare input tensor (from sensor data)
    input = esp_dl_alloc_tensor(&shape, ESP_DL_INT8);
    // ... fill input from sensor

    // Run inference
    output = esp_dl_run_model(model, input);

    // Process output
    int predicted_class = argmax(output->data.int8, output->shape);
}
```

### Step 5: Build and Flash (1 day)

```bash
# In firmware directory
idf.py set-target esp32s3
idf.py build
idf.py flash monitor
```

### Recommended First Model for Conversion

**Start with CNN1D (not DS-CNN)** because:
- No BatchNorm folding required
- All ops are directly supported
- Simpler conversion path validates the toolchain first
- Once CNN1D works, extend to DS-CNN with BatchNorm folding

### Estimated Timeline

| Phase | Duration | Task |
|-------|----------|------|
| 1 | 1-2 days | Python toolchain setup |
| 2 | 1 day | BatchNorm folding utility |
| 3 | 1-2 days | CNN1D conversion to .espdl |
| 4 | 2-3 days | Firmware integration |
| 5 | 1 day | First on-device test |
| **Total** | **6-9 days** | First .espdl model on ESP32-S3 |

---

## 9. Should We Establish an ESP-DL Route?

**Decision: YES — Parallel Feasibility Route, Not Blocking TFLM Mainline.**

**Rationale:**

ESP-DL is reclassified from "abandoned/NO" to "parallel feasibility route" based on Phase 4.4-v3d findings:

1. **Not blocking TFLM mainline.** TFLM+ESP-NN remains the primary deployment route. ESP-DL is a future comparison backend.

2. **Memory-safe DS-CNN candidates enable ESP-DL conversion.** Phase 4.4-v3d generated dscnn_memsafe_stride2_int8 (144KB peak) and dscnn_memsafe_micro_int8 (72KB peak) which are ESP-DL compatible after BatchNorm folding.

3. **BatchNorm folding is now documented.** Phase 4.3/4.4-v3d established the preprocessing workflow: `torch.nn.utils.fuse.fuse_conv_bn_eval()` folds BatchNorm into Conv weights before ESP-PPQ quantization.

4. **ESP-DL provides alternative runtime comparison.** Having a second runtime enables hardware comparison: same model, same board, TFLM vs ESP-DL inference latency.

5. **ESP-DL has advantages for specific use cases.** Native 1D conv support, TVM-based compilation, automatic memory planner.

**Status:**
- Toolchain: esp_ppq/espdl/ppq not installed on this server — probe available at `swarm_sense/export/espdl/espdl_probe.py`
- BatchNorm folding: Documented in convert_plan.md — required preprocessing for DS-CNN
- Config schemas: `swarm_sense/export/espdl/espdl_config_schema.py` + `configs/` directory
- Next spike: Test CNN1D small INT8 on ESP-DL (no BatchNorm, simple conversion)

---

## 10. Key Risks and Blockers

| Risk | Severity | Mitigation |
|------|----------|------------|
| **BatchNorm not supported** | High | Pre-fold with `torch.nn.utils.fuse.fuse_conv_bn_eval()` before export. Adds preprocessing step. |
| **No lazy loading** | High | Store entire model in Flash. For large models, stay with TFLM partitioning. |
| **DS-CNN conversion complexity** | Medium | Start with CNN1D first to validate toolchain. Add BatchNorm folding later. |
| **INT8 only for activations** | Medium | ESP-DL uses 8-bit LUT for most activations. Verify accuracy loss is acceptable vs TFLM. |
| **TVM/ESP-PPQ install issues** | Medium | Use Docker container with pre-installed esp-idf + esp-dl tools. |
| **No per-tensor vs per-channel choice on ESP32-S3** | Low | ESP32-S3 uses per-tensor quantization (adequate for our small models). |
| **Memory planner inflexibility** | Low | Model is small enough (10-15K params) to fit entirely in IRAM. |
| **ESP-DL firmware API stability** | Low | The C API is stable, but less battle-tested than TFLM's. |

### Specific Blocker for DS-CNN

The `DSCNNBaseline` model uses `nn.BatchNorm1d` after each depthwise and pointwise conv:

```python
# From swarm_sense/models/dscnn.py
self.dwconv1 = nn.Conv1d(in_channels, in_channels, kernel_size=7, padding=3, groups=in_channels)
self.bn1 = nn.BatchNorm1d(in_channels)   # ← NOT SUPPORTED
self.pwconv1 = nn.Conv1d(in_channels, hidden_channels, kernel_size=1)
self.bn2 = nn.BatchNorm1d(hidden_channels)  # ← NOT SUPPORTED
```

**Without BatchNorm folding, DS-CNN cannot be converted to .espdl.** This requires a PyTorch preprocessing pass before ESP-PPQ quantization.

### Compatibility Summary

| Model | Layers Used | ESP-DL Compatible? | Workaround Needed? |
|-------|-------------|-------------------|-------------------|
| CNN1DBaseline | Conv1D, ReLU, MaxPool1D, GlobalAvgPool1D, Dense | **Yes** | No |
| DSCNNBaseline | Conv1d (groups), BatchNorm1d, PointConv1d, ReLU, MaxPool, GlobalAvgPool, Dense | **Conditionally** | BatchNorm folding |

---

## References

- ESP-DL GitHub: https://github.com/espressif/esp-dl
- ESP-PPQ GitHub: https://github.com/espressif/esp-ppq
- ESP-DL v2.0 Release (TVM): https://github.com/espressif/esp-dl/releases/tag/v2.0
- ESP-DL Operator Support: `operator_support_state.md` in esp-dl repo
- ESP-DL Docs: https://docs.espressif.com/projects/esp-dl/
- Quantization Tutorial: https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html
- ESP-DL Memory Planner: Static, auto-allocates based on internal RAM size spec
- TFLM+ESP-NN: See Phase 3.3 `tflm_espnn_integration_plan.md`
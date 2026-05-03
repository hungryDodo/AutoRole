# Phase 4.9 ESP-DL Parallel Route Update

**Date:** 2026-05-03
**Status:** Parallel Feasibility Route (Not Production)

## ESP-DL Toolchain Status

ESP-DL is a **parallel feasibility route**, not the production path. The main inference runtime remains TFLM.

| Component | Status | Notes |
|-----------|--------|-------|
| `espdl` Python package | Not installed | Would provide ESP-DL model format support |
| `esp_ppq` package | Not installed | Espressif's PPQ-based quantization tool |
| `ppq` package | Not installed | Base quantization framework |
| ESP-IDF esp-dl component | Unknown | Check via idf.py |

**Current Status:** `espdl_probe.py` reports all components unavailable.

**Install Command:**
```bash
pip install esp-ppq apache-tvm
```

## Conversion Path: PyTorch -> ONNX -> ESP-DL

```
PyTorch Model (float32)
    |
    v  [Optional: BatchNorm folding for DS-CNN]
    |
    v
ONNX Export (onnxruntime)
    |
    v  [esp_ppq.espdl_quantize_torch]
    |
    v
ESP-DL Format (.espdl, .info, .json)
    |
    v  [esp_dl_load_model() in firmware]
    |
    v
ESP-DL Runtime Inference
```

## Profiling Fields for ESP-DL Conversion

When converting CNN1D_SMALL to ESP-DL, collect these fields:

| Field | Description | Target |
|-------|-------------|--------|
| `espdl_size` | Size of .espdl binary blob | < 256KB |
| `load_success` | Whether model loads from Flash | true/false |
| `internal_ram` | IRAM usage during inference | < 64KB |
| `psram` | PSRAM bytes allocated | < 512KB |
| `invoke_us` | Inference latency (microseconds) | < 50ms |
| `accuracy_delta` | Accuracy vs. float reference | < 2% |

## Existing ESP-DL Code Assets

| File | Purpose |
|------|---------|
| `swarm_sense/export/espdl/espdl_probe.py` | Toolchain availability probe |
| `swarm_sense/export/espdl/espdl_config_schema.py` | Config dataclasses + CNN1D_SMALL config |
| `swarm_sense/export/espdl/convert_plan.md` | Full conversion walkthrough |
| `swarm_sense/export/espdl/flash_store.py` | Mock Flash storage for ESP-DL blobs |
| `swarm_sense/export/espdl/model_registry.py` | Model tracking |
| `swarm_sense/export/espdl/role_head_manager.py` | Role head management |
| `swarm_sense/export/espdl/backbone_manager.py` | Backbone management |
| `swarm_sense/export/espdl/config_examples/` | Per-model YAML configs |

## Minimal Next Spike: CNN1D_SMALL -> ESP-DL

### Prerequisites
```bash
pip install esp-ppq apache-tvm torch onnx
```

### Steps
1. Run `espdl_probe.py` to verify toolchain
2. Use existing `CNN1D_SMALL_INT8_CONFIG` from `espdl_config_schema.py`
3. Run batch norm folding (CNN1D_SMALL uses no BatchNorm, skip this)
4. Export to ONNX: `torch.onnx.export(model, dummy_input, "cnn1d_small.onnx")`
5. Quantize: `espdl_quantize_torch(model=..., input_shape=[1,128,9], ...)`
6. Profile: measure `espdl_size`, `invoke_us`, `internal_ram`, `psram`

### CNN1D_SMALL Config (from espdl_config_schema.py)
```python
CNN1D_SMALL_INT8_CONFIG = ESPDLConfig(
    model_name="cnn1d_small_int8",
    architecture="cnn1d",
    input_spec=InputSpec(shape=[1, 128, 9], dtype="float32", name="input"),
    quantization=QuantSpec(format="QDQ", scheme="WSym"),
    batch_norm_folding=False,  # CNN1D has no BatchNorm
)
```

## Decision Criteria

ESP-DL becomes production candidate if:
- Toolchain installs without conflicts
- CNN1D_SMALL converts successfully and accuracy delta < 2%
- `invoke_us` < 50ms on ESP32-S3
- `internal_ram` < 64KB (fits in IRAM)
- Flash blob `espdl_size` < 256KB

Otherwise, ESP-DL remains a documented parallel route with no further investment.
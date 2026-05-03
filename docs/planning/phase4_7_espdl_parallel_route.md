# ESP-DL Parallel Feasibility Route — Phase 4.7 Status

## Route Classification

| Route | Status | Phase 4.7 Blocking? |
|-------|--------|---------------------|
| TFLM+ESP-NN (mainline) | PRIMARY | Yes |
| ESP-DL (parallel) | FEASIBILITY | No |

## Status: Parallel Feasibility Route — NOT Blocking

ESP-DL is maintained as a **parallel feasibility investigation route**, not a blocking path. It is kept to enable future hardware comparisons and as a contingency route.

## What This Means

1. **Not blocking**: Phase 4.7 autonomy work proceeds independently on TFLM+ESP-NN
2. **Future comparison**: Enable ESP-DL vs TFLM+ESP-NN benchmark on identical ESP32-S3 hardware
3. **Spike/contingency route**: Retain capacity if TFLM+ESP-NN encounters unsolvable constraints
4. **Requires preprocessing**: BatchNorm folding is required before DS-CNN export (ESP-DL does not support BatchNorm)
5. **ESP-DL is NOT board-ready**: Firmware stubs exist but have no real implementation

## Current Status

### Tooling (espdl_probe.py)

Probe returns JSON status. All tools currently report as unavailable:

```json
{
  "esp_ppq": "unavailable",
  "espdl": "unavailable",
  "ppq": "unavailable",
  "python_version": "3.10.13 ...",
  "status": "missing",
  "note": "ESP-DL toolchain not installed. ESP-DL is a parallel feasibility route, not blocking TFLM mainline."
}
```

### Config Schema (espdl_config_schema.py)

Imports cleanly and `validate_config()` works. Validates YAML config dicts with `model`, `quantization`, `memory`, and `espdl` sections.

### Firmware Stubs

ESP-DL firmware files exist at:
`firmware/esp32s3_swarmsense/components/swarmsense_model/espdl_model.h`
`firmware/esp32s3_swarmsense/components/swarmsense_model/espdl_model.c`

Both are **stubs** that return `ESP_DL_ERR_NOT_IMPLEMENTED` for all operations. They are NOT board-ready.

## Operations: Needed vs ESP-DL Supported

### Operations Required by Our Models

| Operation | Required For | ESP-DL Support |
|-----------|-------------|----------------|
| conv2d (INT8) | DS-CNN, CNN1D | Supported |
| depthwise_conv2d (INT8) | DS-CNN | Supported |
| dense/linear (INT8) | MLP, output layer | Supported |
| max_pool2d | DS-CNN, CNN1D | Supported |
| avg_pool2d | DS-CNN, CNN1D | Supported |
| relu / relu6 | Most models | Supported |
| softmax | Output layer | Supported |
| add (element-wise) | Residual connections | Supported |
| **batch_norm** | DS-CNN post-conv | **NOT supported** |
| batch_normalization | DSCNN | **NOT supported** |
| sigmoid | Alternative activation | Supported |
| **lstm** | Sequence models | **NOT supported** |
| **gru** | Sequence models | **NOT supported** |

### Key Gap: BatchNorm Support

ESP-DL does **not** support `batch_norm` or `batch_normalization` operations. DS-CNN uses post-convolution BatchNorm, which must be folded into the conv bias prior to ESP-DL export. This is the primary preprocessing requirement.

### Memory Model Concern

ESP-DL requires the full model weights to be loaded into RAM. There is no lazy loading. On ESP32-S3 with ~512KB SRAM limit, this constrains which models can fit. TFLM+ESP-NN uses a tensor arena with dynamic allocation and lazy weight loading.

## Next Steps (if ESP-DL route is revived)

1. **BatchNorm Folding Pipeline**: Fold all DS-CNN BatchNorm layers into conv biases before export
2. **Memory Budget Verification**: Verify that folded DS-CNN fits within 512KB SRAM
3. **ESP-PPQ Integration**: Use ESP-PPQ for post-training INT8 quantization with calibration data
4. **Toolchain Setup**: Install esp_ppq and espdl in an isolated environment
5. **Firmware Implementation**: Replace stubs in espdl_model.c with actual ESP-DL invoke calls
6. **Board Benchmark**: Compare ESP-DL vs TFLM+ESP-NN on identical ESP32-S3 hardware

## Relationships

- **Phase 4.7 (current)**: Autonomy work on TFLM+ESP-NN — NOT blocked by ESP-DL
- **Future comparison**: ESP-DL benchmark after Phase 4.7 autonomy targets are met
- **Contingency**: ESP-DL route can be revived if TFLM+ESP-NN hits unsolvable constraints

## Key Files

| File | Purpose |
|------|---------|
| `swarm_sense/export/espdl/espdl_probe.py` | Tooling availability probe (JSON output) |
| `swarm_sense/export/espdl/espdl_config_schema.py` | Config validation schema |
| `firmware/esp32s3_swarmsense/components/swarmsense_model/espdl_model.h` | Firmware API (stub) |
| `firmware/esp32s3_swarmsense/components/swarmsense_model/espdl_model.c` | Firmware implementation (stub) |
| `docs/planning/phase4_3_espdl_espppq_feasibility.md` | Detailed feasibility from Phase 4.3 |
| `docs/planning/phase4_4_v3c_espdl_feasibility_status.md` | Phase 4.4-v3c status update |

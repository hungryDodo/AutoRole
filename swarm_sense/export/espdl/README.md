# ESP-DL + ESP-PPQ Export Approach

**Status:** Research complete; no active implementation branch

## Overview

ESP-DL (Espressif Deep Learning Library) is Espressif's native neural network inference framework for ESP-series chips, distinct from TFLM (TensorFlow Lite for Microcontrollers) + ESP-NN. This directory would contain tooling to convert PyTorch models to ESP-DL's `.espdl` format using ESP-PPQ quantization.

## When to Use ESP-DL

ESP-DL may be worth revisiting if:
- TFLM+ESP-NN fails to meet latency/throughput targets after profiling (Phase 4.x on-device benchmarks)
- Espressif adds native lazy-loading support to ESP-DL
- A specific ESP-DL op optimization (e.g., hardware-accelerated LSTM) becomes critical for the router

## What This Would Provide

1. **TVM-based conversion pipeline** from PyTorch → ONNX → .espdl
2. **Native INT8 inference** with per-tensor quantization (ESP32-S3)
3. **Automatic dual-core scheduling** for Conv and DepthwiseConv ops
4. **Static memory planner** optimizing internal RAM usage
5. **8-bit LUT activation** for non-ReLU ops (Sigmoid, Tanh, etc.)

## Critical Limitations

- **No BatchNorm support** — must pre-fold via `torch.nn.utils.fuse.fuse_conv_bn_eval()`
- **No lazy loading** — entire model loaded at startup
- **No dynamic batch** — batch_size must be 1
- **DS-CNN requires preprocessing** — BatchNorm folding step before quantization
- **Less mature than TFLM+ESP-NN** — fewer examples, sparser documentation

## Architecture Compatibility

| Layer | CNN1D | DS-CNN | Notes |
|-------|-------|--------|-------|
| Conv1D (std) | Supported | Supported | groups=1 |
| Conv1D (depthwise) | N/A | Supported | groups=in_channels |
| BatchNorm1d | N/A | **Not supported** | Must fold into Conv |
| ReLU/LeakyReLU | Supported | Supported | |
| MaxPool1D | Supported | Supported | |
| GlobalAvgPool1D | Supported | Supported | |
| Dense (Gemm) | Supported | Supported | |

## Current Decision: Do Not Proceed

Per Phase 4.3 feasibility assessment, ESP-DL is **not recommended** as the primary runtime because:
1. TFLM+ESP-NN is already working (Phase 3.5 build demonstrated)
2. BatchNorm handling requires error-prone manual preprocessing for DS-CNN
3. No lazy loading is a blocker for multi-model firmware
4. Lower community maturity

## Next Steps if Revisiting

1. Set up ESP-DL toolchain in Docker container
2. Create `fold_batchnorm.py` utility for DS-CNN
3. Validate CNN1D conversion first (no BatchNorm)
4. Profile on ESP32-S3 and compare vs TFLM+ESP-NN
5. Re-evaluate if latency or memory gains are significant

## Files in This Directory

- `README.md` — this file
- `convert_plan.md` — step-by-step conversion workflow
- `config_examples/` — placeholder for model-specific conversion configs
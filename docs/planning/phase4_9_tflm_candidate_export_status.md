# Phase 4.9 TFLM Candidate Export Status

## Overview

This document describes the TFLite+ESP-NN candidate export path for Phase 4.9 NAS-discovered models.

## Export Pipeline Components

### 1. INT8 Quantization (`int8_export.py`)
- Uses TensorFlow Lite Converter with representative dataset calibration
- Supports CNN1D and DS-CNN architectures
- Input shapes: (1, 128, 9) for standard, (1, 64, 9) for tiny variants
- INT8 quantization with scale/zero_point extraction

### 2. Memsafe Variants (`export_memsafe_variants.py`)
- Generates stride2, stride4, and micro variants for memory safety
- Uses DepthwiseConv2D + Conv2D pipeline
- INT8 quantization via representative dataset
- Exports TFLite + metadata JSON

### 3. Model Store (`model_store/`)
- `backbone_manager.py`: Shared backbone management
- `role_head_manager.py`: Role head architecture management
- `flash_store.py`: Flash model storage
- `model_registry.py`: Model version tracking

## Current Export Readiness

### CNN1D Family
| Variant | Status | Notes |
|---------|--------|-------|
| CNN1D_SMALL_INT8 | **Ready** | Best performer (0.9467 F1, 38.6ms) |
| CNN1D_TINY_INT8 | **Ready** | Small model (0.7349 F1, 38.6ms) |
| CNN1D depthwise variants | **Exportable** | via int8_export.py |
| Pareto candidate (cnn1d_ch4_k3_b1_s2_dw_pool2_int8) | **Exportable** | Low latency (13.5ms), 116 params |

### DS-CNN Memsafe Family
| Variant | Status | Notes |
|---------|--------|-------|
| dscnn_memsafe_stride4 | **Ready** | Good accuracy (0.9345 F1, 85.9ms) |
| dscnn_memsafe_micro | **Ready** | Micro variant (0.7851 F1, 98.9ms) |
| dscnn_memsafe_stride2 | **Ready** | Mid-range (170.7ms) |
| dscnn_stride2 | **Exportable** | via export_memsafe_variants.py |

### TCN-lite and MLP
| Variant | Status | Notes |
|---------|--------|-------|
| TCN variants | **Not yet exported** | Requires integration |
| MLP variants | **Not yet exported** | Requires integration |

## INT8 TFLite Generation Readiness

The INT8 export pipeline is implemented with:
1. Representative dataset generation for calibration
2. TFLiteConverter with OPTIMIZE.DEFAULT
3. INT8 input/output type specification
4. Quantization metadata extraction (scale, zero_point)

**Current limitation**: The actual TensorFlow conversion is stubbed out in `int8_export.py`. Full implementation would require:
1. Actual Keras model building
2. Concrete function extraction
3. TFLite conversion with representative dataset

## model_data Generation

For ESP32-S3 deployment, each candidate needs:

1. **TFLite model file**: INT8 quantized .tflite file
2. **Quantization parameters**:
   - input_scale, input_zero_point
   - output_scale, output_zero_point
3. **Model metadata**:
   - model_id, architecture, channels/kernel/block config
   - expected latency (from surrogate model)
   - param count, memory estimate

### Pareto Candidate model_data Example
```yaml
model_id: cnn1d_ch4_k3_b1_s2_dw_pool2_int8
architecture: cnn1d
channels: 4
kernel_size: 3
blocks: 1
stride: 2
depthwise: true
pool_size: 2
dtype: int8
estimated_latency_us: 13515
estimated_memory_kb: 0.11
param_count: 116
```

## Export Path Steps

1. **Build Keras model** from architecture config
2. **Convert to TFLite** with INT8 quantization
3. **Extract quantization metadata** (scale, zero_point)
4. **Generate model_data** YAML/JSON
5. **Write to flash store** via flash_store.py

## Integration Points

- `swarm_sense/export/model/int8_export.py`: INT8 quantization
- `swarm_sense/export/model_store/flash_store.py`: Flash storage
- `swarm_sense/export/model_store/model_registry.py`: Version tracking

## Known Working Exports

From Phase 4.4-v3 experiments:
- CNN1D_SMALL: 38,615us, 64KB, F1=0.9467
- DS-CNN_V2_TINY: 340,380us, 128KB, F1=0.9446

## Next Steps for Full Export

1. **Complete Keras model building** for discovered candidates
2. **Integrate actual TFLite conversion** (currently stubbed)
3. **Add model_data YAML generation** for ESP32 deployment
4. **Verify on-target** with ESP32-S3 board
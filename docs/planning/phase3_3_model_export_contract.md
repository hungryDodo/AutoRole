# Phase 3.3 Model Export Contract — DS-CNN for ESP32-S3

**Date:** 2026-04-28
**Status:** COMPLETE (contract defined; TFLite conversion SKIPPED — TensorFlow unavailable)

## Target Model

- **Architecture**: DSCNNBaseline from swarm_sense/models/dscnn.py
- **Purpose**: HAR window classification (PAMAP2/MHEALTH)
- **Variant**: tiny/medium for ESP32-S3 (hidden_channels=32 or 64)

## Input Specification

| Parameter | Value |
|-----------|-------|
| Shape | (window_size, in_channels) |
| PAMAP2 window | (512, 9) per node — 3 nodes × 9 channels |
| MHEALTH window | (500, ~3-15) per node — variable by sensor |
| Layout | NHWC or NCHW — specify (N=batch, H=window, W=1, C=channels) |

**Issue**: PAMAP2 uses 9 channels/node, MHEALTH uses variable. For initial export, use a fixed shape.

## Output Specification

| Parameter | Value |
|-----------|-------|
| Type | logits (float32) or softmax probabilities |
| Shape | (num_classes,) per window |
| num_classes | 13 (MHEALTH) or 12 (PAMAP2) |
| Label extraction | argmax(logits) → predicted_label |
| Confidence | max(softmax(logits)) |
| Margin | softmax[argmax] - softmax[sorted_desc[1]] |

## Quantization Plan

1. **float32 baseline**: torch model → traced torchscript → C array
2. **int8 TFLite target**: CONVERSION SKIPPED (no TensorFlow)
3. **Fallback path**: PyTorch inference only for host smoke

## MCU Constraints

| Metric | Estimate |
|--------|----------|
| Flash (weights) | ~200-500 KB (hidden_channels=64) |
| Tensor Arena | ~40-60 KB (TFLM estimate) |
| RAM (activations) | ~20 KB |
| Inference latency | TBD on real board |

## Integration with Router Pipeline

```
sensor_window → DSCNN_inference → logits → [label, confidence, margin] → swarmsense_protocol → radio
```

1. DSCNN outputs logits: shape (num_classes,)
2. softmax + argmax → predicted_label
3. softmax → confidence = max(softmax)
4. softmax → margin = softmax[top1] - softmax[top2]
5. swarmsense_encode_msg() → 12-byte wire format
6. swarmsense_select_specialist() → selected node

## Export Artifact Contract

The exported model must provide:
1. `inference(input_window: np.ndarray) -> logits: np.ndarray`
2. `get_metadata() -> {in_channels, num_classes, window_size}`
3. C header with model weights as `const unsigned char model_data[]`

## What Was Skipped

- TFLite flatbuffer conversion — requires TensorFlow which is not installed
- int8 quantization — requires representative dataset + TFLite converter
- ESP-NN kernels — requires ESP-IDF ESP-NN component

## What Works

- PyTorch torchscript trace export
- NumPy host inference smoke
- C array generation from state_dict (weights only)
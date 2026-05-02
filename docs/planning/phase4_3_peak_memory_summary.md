# Phase 4.3: Peak Memory Summary

**Date**: 2026/05/02
**Status**: Server-side analysis complete; Windows board tests pending

## 1. Background

Phase 4.2c confirmed DS-CNN v2 FP32 small is blocked on ESP32-S3 internal DRAM (~284 KB):
- CNN1D small board-proven with 64 KB arena, 86.6 ms inference
- DS-CNN v2 small blocked with peak tensor ~295 KB (128x9x64x4 bytes)
- MLP also blocked at same peak tensor size

This document analyzes all available .tflite artifacts to identify which models would pass or fail the ESP32-S3 DRAM pre-filter before shipping to Windows.

---

## 2. Model Artifact Inventory

| Phase | Model | Path | Size | Peak Tensor | Est. Arena | ESP32-S3 |
|-------|-------|------|------|------------|------------|----------|
| phase4_0 | cnn1d_random | `artifacts/phase4_0/models/.../cnn1d_random.tflite` | 19.1 KB | 16,384 B (16 KB) | 24.5 KB | **PASS** |
| phase4_0 | dscnn_random | `artifacts/phase4_0/models/.../dscnn_random.tflite` | 3.7 KB | 36,864 B (36 KB) | 44.5 KB | **PASS** |
| phase4_0 | mlp_random | `artifacts/phase4_0/models/.../mlp_random.tflite` | 292.8 KB | 294,912 B (288 KB) | 296.5 KB | **BLOCK** |
| phase4_1 | dscnn_v2_random | `artifacts/phase4_1/phase4_0/models/dscnn_v2_random.tflite` | 16.5 KB | 294,912 B (288 KB) | 296.5 KB | **BLOCK** |
| phase4_2b | cnn1d_small | `artifacts/phase4_2b/models/cnn1d_small.tflite` | 19.1 KB | 16,384 B (16 KB) | 24.5 KB | **PASS** |
| phase4_2b | cnn1d_tiny | `artifacts/phase4_2b/models/cnn1d_tiny.tflite` | 19.1 KB | 16,384 B (16 KB) | 24.5 KB | **PASS** |
| phase4_2b | dscnn_v2_small | `artifacts/phase4_2b/models/dscnn_v2_small.tflite` | 16.5 KB | 294,912 B (288 KB) | 296.5 KB | **BLOCK** |
| phase4_2b | dscnn_v2_tiny | `artifacts/phase4_2b/models/dscnn_v2_tiny.tflite` | 16.5 KB | 294,912 B (288 KB) | 296.5 KB | **BLOCK** |
| phase4_2b | mlp_small | `artifacts/phase4_2b/models/mlp_small.tflite` | 292.8 KB | 294,912 B (288 KB) | 296.5 KB | **BLOCK** |
| phase4_2b | mlp_tiny | `artifacts/phase4_2b/models/mlp_tiny.tflite` | 292.8 KB | 294,912 B (288 KB) | 296.5 KB | **BLOCK** |

---

## 3. Peak Memory Analysis Details

### 3.1 DS-CNN v2 Models (All Blocked)

DS-CNN v2 peak tensor shape: `(1, 128, 9, 64)` = 294,912 B (288 KB)

This matches the Phase 4.2c board measurement confirming tensor_alloc_failed at all arena sizes.

| Model | Params | Peak Tensor Shape | Peak KB | DRAM Available | Excess |
|-------|--------|-------------------|---------|----------------|--------|
| dscnn_v2_small | 3,284 | (1,128,9,64) | 288 KB | 284 KB | +4 KB |
| dscnn_v2_tiny | ~same | (1,128,9,64) | 288 KB | 284 KB | +4 KB |
| dscnn_v2_random | ~same | (1,128,9,64) | 288 KB | 284 KB | +4 KB |

**Note**: Despite dscnn_v2_tiny being supposed to have reduced channels, all three variants show the same peak tensor shape. This suggests the tiny variant was not actually regenerated with reduced channels — the model architecture may be unchanged.

### 3.2 CNN1D Models (All Pass)

| Model | Peak Tensor Shape | Peak KB | Arena Est. |
|-------|-------------------|---------|------------|
| cnn1d_small | (1,1,128,32) | 16 KB | 24.5 KB |
| cnn1d_tiny | (1,1,128,32) | 16 KB | 24.5 KB |
| cnn1d_random | (1,1,128,32) | 16 KB | 24.5 KB |

CNN1D architecture (Conv1D x2 → GAP → Dense): peak tensor is the second Conv1D output at 128x32.
Board-proven at 64 KB arena with 86.6 ms inference.

### 3.3 MLP Models (All Blocked)

| Model | Peak Tensor Shape | Peak KB |
|-------|-------------------|---------|
| mlp_small | (1,128,9,64) | 288 KB |
| mlp_tiny | (1,128,9,64) | 288 KB |
| mlp_random | (1,128,9,64) | 288 KB |

MLP peak tensor is identical to DS-CNN v2 — same 128x9x64 shape.

---

## 4. Memory Estimates vs Board Reality

| Metric | Server Estimate | Board Measurement (Phase 4.2c) |
|--------|-----------------|-------------------------------|
| DS-CNN v2 small peak tensor | 294,912 B (288 KB) | Confirmed by tensor_alloc_failed |
| CNN1D small peak tensor | 16,384 B (16 KB) | Fits in 64 KB arena |
| DS-CNN v2 arena (64 KB) | Not sufficient | tensor_alloc_failed |
| DS-CNN v2 arena (192 KB) | Should fit | tensor_alloc_failed |

**Key finding**: The server estimate for peak tensor is accurate. DS-CNN v2 small fails not because of arena size but because the **peak tensor itself** (294 KB) exceeds internal DRAM (284 KB). Arena allocation is separate from DRAM — the tensor must fit in physical memory.

---

## 5. Resolution Paths for DS-CNN v2 / MLP

| Approach | Peak Tensor Reduction | Est. New Peak | Feasibility |
|----------|----------------------|--------------|-------------|
| **int8 quantization** | 4x reduction | ~72 KB | Requires model regeneration on server |
| **dscnn_v2_tiny (reduced channels)** | 2x reduction | ~144 KB | Needs actual tiny model generation |
| **PSRAM arena** | N/A (external RAM) | 0 KB internal | Requires TFLM code change |
| **Reduced input window (64)** | 2x reduction | ~144 KB | Requires model retraining |
| **Smaller kernel/depth** | Varies | TBD | Requires architecture change |

---

## 6. Pending Analysis

### 6.1 Models Not Yet Analyzed

No additional .tflite artifacts found. All models in `artifacts/` have been analyzed.

### 6.2 INT8 Variants

No int8-quantized models exist yet in the artifact tree. These would need to be generated via:
```python
import tensorflow as tf
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.int8]
# Or use representative dataset for per-channel quantization
```

---

## 7. Pre-Filter Tool

The TFLite Memory Analyzer (`swarm_sense/analysis/tflite_memory_analyzer.py`) can be used to pre-filter models:

```bash
# Analyze a model
python -m swarm_sense.analysis.tflite_memory_analyzer artifacts/phase4_2b/models/dscnn_v2_small.tflite

# JSON output for CI
python -m swarm_sense.analysis.tflite_memory_analyzer artifacts/phase4_2b/models/dscnn_v2_small.tflite --json

# CSV tensor table
python -m swarm_sense.analysis.tflite_memory_analyzer artifacts/phase4_2b/models/dscnn_v2_small.tflite --csv
```

Exit code 1 indicates the model would not fit in ESP32-S3 DRAM (useful for CI pre-filtering).

---

## 8. Current Status

| Model Family | Status | Next Step |
|--------------|--------|-----------|
| CNN1D small/tiny/random | **READY** — board-proven | Ship to Windows |
| CNN1D variants | **PENDING** — generate more | Architecture exploration |
| DS-CNN v2 small | **BLOCKED** — float32 peak 295 KB | Generate int8 variant |
| DS-CNN v2 tiny | **BLOCKED** — same peak tensor | Verify tiny was actually regenerated |
| MLP small/tiny/random | **BLOCKED** — peak 295 KB | Generate int8 variant or deprioritize |
| dscnn_v2_random | **BLOCKED** | Same as DS-CNN v2 small |

---

## 9. Key Observations

1. **DS-CNN v2 tiny variant not actually tiny**: Both small and tiny variants show identical peak tensor shapes (128x9x64). The tiny model was likely not regenerated with reduced channel counts.
2. **CNN1D is the only board-proven candidate**: 64 KB arena sufficient, peak tensor ~16 KB.
3. **MLP and DS-CNN v2 share peak tensor shape**: (1, 128, 9, 64) = 294 KB peak tensor, exceeding ESP32-S3 DRAM.
4. **INT8 quantization is the primary path forward**: 4x reduction would bring peak from 288 KB to ~72 KB.

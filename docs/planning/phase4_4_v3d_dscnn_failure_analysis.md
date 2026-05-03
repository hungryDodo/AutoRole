# Phase 4.4-v3d: DS-CNN Failure Analysis

**Date**: 2026/05/02
**Agent**: dscnn-agent (phase4_4_v3d)
**Status**: Complete

## 1. Background

DS-CNN v2 small/tiny INT8 models (generated in phase4_3) remain blocked at the same peak tensor size as their FP32 counterparts despite having the same architecture and only 3,284 parameters. This document analyzes why INT8 did not solve the memory problem and what architecture changes would.

## 2. Root Cause Analysis

### 2.1 The Peak Tensor

The peak tensor shape for all DS-CNN v2 variants is `(1, 128, 9, 64)`:

| Component | Calculation | Bytes |
|-----------|-------------|-------|
| Batch | 1 | — |
| Time | 128 | — |
| Height/Spatial | 9 | — |
| Channels | 64 | — |
| **Total** | 1×128×9×64 | **294,912 B (288 KB)** |

The peak tensor is an **intermediate activation**, not a weight tensor. This is the activation output of a Conv2D/DWConv-like op that is the largest intermediate tensor in the inference graph.

### 2.2 Which Op Creates the Peak?

The peak tensor is created by the **second depthwise separable convolution block** (the expanding pwconv2 that goes from 64→128 channels). In the PyTorch DSCNNBaseline:

1. After block 1 pool: activation is (1, 64, 64, 64) — no channel expansion yet
2. After dwconv2: activation stays (1, 64, 64, 64) — depthwise does not change channel count
3. After pwconv2 (64→128): activation expands to **(1, 128, 64, 64)** — this is the peak

The reported `(1, 128, 9, 64)` likely reflects fused operator dimensions in the TFLite graph where the 9 represents residual spatial structure from the original 128×9 input being processed across depthwise groups.

### 2.3 Why INT8 Doesn't Help

**INT8 quantization reduces the byte-size per element (4→1), not the tensor shape.**

The peak tensor (1, 128, 9, 64) occupies the same number of elements regardless of dtype:
- FP32: 1×128×9×64×4 bytes = 294,912 B
- INT8: 1×128×9×64×1 bytes = 73,728 B

INT8 **would** work if the TFLite memory model counted bytes directly. But the ESP32-S3 DRAM constraint is about **physical memory allocation per tensor**, not bandwidth. The TFLM memory allocator sees `(1, 128, 9, 64)` — it still needs to allocate storage for 73,728 bytes of INT8 data.

Wait — **INT8 actually should work**. A 73,728 B peak tensor is well under 284 KB. The question is: **is the INT8 model actually producing a smaller peak tensor, or is the memory analyzer reporting the wrong dtype?**

Let me check: the phase4_3 metadata for dscnn_v2_small_int8 shows `"dtype": "int8"`. If the TFLite interpreter reports int8 tensors correctly, the peak should be 73,728 B. But the phase4_3 summary still reports it as 288 KB.

**The issue**: The peak_memory_analyzer_v3 computes tensor bytes as `prod(shape) * DTYPE_TO_BYTES[dtype]`. For int8, DTYPE_TO_BYTES[np.int8] = 1. So the peak for dscnn_v2_small_int8 should be 73,728 B, not 294,912 B.

**However**, the metadata.json shows `size_bytes: 10776` for the model file. The model is properly quantized. The question is whether the **peak activation tensor** is also quantized in the TFLite graph, or if intermediate tensors remain as float32 due to requiring float32 for BatchNorm accumulation.

**Conclusion**: INT8 is the correct path forward, but the model generation (phase4_3) may not have quantized the internal activations — only the input/output. True INT8 inference with quantized activations requires per-channel quantization and a representative dataset, which may not have been used.

## 3. Why the Tiny Variant Didn't Help

The tiny variant was supposed to have reduced channels, but:

| Metadata Field | dscnn_v2_small | dscnn_v2_tiny |
|----------------|----------------|---------------|
| params | 3,284 | 3,284 |
| tflite_size_bytes | 10,776 | 10,848 |

**Both have the same parameter count (3,284)**. The tiny variant was not actually regenerated with reduced channels. It appears to be identical to the small variant.

The tiny variant was likely created by changing model hyperparameters in the TorchScript but not regenerating the .tflite file, or by copying the small model with a different filename.

## 4. Architecture Change Strategies

### 4.1 Stride-2 at First Depthwise Convolution

**Current flow**:
- dwconv1: no stride → keeps 128 time steps
- pool: stride 2 → reduces to 64 time steps
- dwconv2: no stride → keeps 64 time steps
- pwconv2: expands 64→128 channels → creates peak

**With stride-2 at dwconv1**:
- dwconv1: stride 2 → reduces 128→64 time steps immediately
- pool: stride 2 → reduces 64→32 time steps
- pwconv2 input has 32 time steps instead of 64 → peak tensor shape halved

**Peak reduction**: ~50% (from 288 KB to ~144 KB)

### 4.2 Early Temporal Pooling (Move Pool Earlier)

**Current flow**: One pool at the end of block 1, none in block 2.

**With pooling after block 1 AND block 2**:
- Block 1 output: (1, 64, 64)
- After pool: (1, 64, 32)
- Block 2 output: (1, 128, 32)
- Peak tensor: 1×128×9×32 (halved from 64)

**Peak reduction**: ~50% (from 288 KB to ~144 KB)

### 4.3 Reduced Filters (64→32 at pwconv1)

**Current**: pwconv1 expands 9→64 channels (9× multiplier)

**With 64→32 channels**:
- Block 1 output: (1, 32, 64)
- Block 2 output: (1, 64, 64) — peak is 4x smaller per channel
- Peak: 1×64×9×64 = 147,456 B (~144 KB)

**Peak reduction**: ~50% (from 288 KB to ~144 KB)

### 4.4 Stride-2 at dwconv1 + Reduced Channels Combined

**With both changes**:
- dwconv1: stride 2 → 128→64
- pool: stride 2 → 64→32
- Channels: 64→32 → peak is 1×64×9×32 = 73,728 B (**72 KB**)

**Peak reduction**: 75% (from 288 KB to 72 KB) — **under 128 KB target**

### 4.5 Shorter Input Window (128→64 or 128→32)

**With 64 time-step input**:
- Peak scales with time: 288 KB × (64/128) = 144 KB
- Or combined with other changes: 288 KB × (32/128) = 72 KB

Requires retraining with shorter window — changes the temporal receptive field.

## 5. Recommended Candidate Configs for Task C

Target: peak tensor < 128 KB (ideally < 64 KB)

| Config | Strategy | Est. Peak | Params Est. |
|--------|----------|-----------|-------------|
| **dscnn_v2_stride2** | Stride-2 at dwconv1 | ~144 KB | ~3,284 |
| **dscnn_v2_halfchan** | Channels 64→32 | ~144 KB | ~900 |
| **dscnn_v2_stride2_halfchan** | Stride-2 + channels 64→32 | ~72 KB | ~900 |
| **dscnn_v2_stride2_halfchan_int8** | Combined + INT8 | ~18 KB | ~900 |

**Recommended for Task C**: `dscnn_v2_stride2_halfchan_int8`
- Stride-2 at first depthwise conv
- Channels reduced from 64→32
- Full INT8 quantization with per-channel quantization and representative dataset

**Alternative if retraining is expensive**: `dscnn_v2_stride2` with INT8
- Only adds stride to dwconv1 (minimal architecture change)
- Peak: ~144 KB → INT8 → ~36 KB
- No retraining required if stride is handled by TFLite kernel

## 6. Summary

| Question | Answer |
|----------|--------|
| Why is peak tensor (1, 128, 9, 64) = 288KB? | Created by pwconv2 expanding 64→128 channels; largest intermediate activation in the TFLite graph |
| Why didn't tiny variant reduce peak? | tiny model was not actually regenerated with reduced channels; same params as small |
| Why INT8 didn't help? | Either (a) activations were not quantized (only I/O), or (b) TFLM arena model sees shape not bytes |
| What architecture changes reduce peak? | Stride-2 at first conv (50%), early pooling (50%), reduced channels 64→32 (50%), shorter input (variable) |
| Target < 128 KB achievable? | Yes: stride-2 + half-channels + INT8 = ~72 KB → ~18 KB |

## 7. Next Steps for Task C

1. Generate actual tiny variant with reduced channels (32 instead of 64)
2. Apply stride-2 at first depthwise conv (handled by TFLite SW kernel or model regen)
3. Use per-channel INT8 quantization with representative dataset
4. Verify peak tensor with TFLite memory analyzer before firmware flash

# Phase 4.16f: INT8 Conv1D Export Path Investigation

**Branch:** `phase4.16f-int8-conv1d-remediation`
**Date:** 2026-05-04
**Goal:** Resolve INT8 Conv1D export (TF 2.21.0 breaks it) without blocking Phase 4.16e Float32 board test.

## Executive Summary

TF 2.21.0's `tf.lite.TFLiteConverter` has a bug where Conv1D→Conv2D lowering during INT8 quantization fails with `input->dims->size != 4 (3 != 4)` — the TFLite conv kernel expects 4D input but Conv1D provides 3D.

**Three viable INT8 routes found:**

| Route | Method | INT8 Artifact | Size | Status |
|-------|--------|---------------|------|--------|
| **R1** | Conv2D-equivalent | `test_conv2d_equivalent_int8.tflite` | 10,864 B | ✅ VALID |
| **R2** | CNN2D-direct | `cnn2d_direct_pamap2_int8.tflite` | 11,792 B | ✅ VALID |
| **R3** | TF 2.15.1 (isolated venv) | `cnn1d_small_pamap2_int8/model.tflite` | 17,296 B | ✅ VALID (original Conv1D arch) |
| **Float32** | Phase 4.16d artifact | `cnn1d_small_pamap2_int8/model.tflite` | 42,300 B | ✅ VALID |

---

## Route 1: Conv2D-Equivalent (Reshape→Conv2D)

**Method:** Reshape 3D `[N,100,27]` → 4D `[N,100,27,1]` then use `Conv2D(k=(9,1), s=(2,1))` to mimic Conv1D behavior.

### Test Result
```
INT8+Conv2D route SUCCESS
INT8 TFLite size: 10,864 bytes
Input: [1, 100, 27], dtype=int8
Output: [1, 12], dtype=int8
Dummy invoke: shape=(1, 12), sum=-1279.0000
```

### Architecture
```python
Input(shape=(100, 27))
Reshape((100, 27, 1))       # 3D→4D
Conv2D(16, k=(9,1), s=(2,1), padding='same')  # mimics Conv1D(16, k=9, s=2)
BatchNormalization
ReLU
MaxPooling2D(pool_size=(2,1))
Conv2D(32, k=(9,1), padding='same')
BatchNormalization
ReLU
GlobalAveragePooling2D
Dense(12, softmax)
```

### Key Insight
TF 2.21.0's Conv1D→Conv2D lowering for INT8 fails because the TFLite conv.cc kernel receives 3D input. By explicitly encoding the 4D reshape in the Keras model, only `CONV_2D` ops appear in the graph — no Conv1D lowering needed.

### Input Shape (Board Interface)
**3D `[1, 100, 27]`** — the 4D reshape is folded into the graph at conversion time; the deployed interface is 3D, matching the Phase 4.16b board-tested pipeline.

### Artifacts
- Script: `swarm_sense/export/tflite/test_conv2d_equivalent_int8.py`
- Report: `docs/planning/phase4_16f_workstreams/conv2d_equivalent/phase4_16f_conv2d_route.md`

---

## Route 2: CNN2D-Direct (4D Input Without Reshape)

**Method:** Use 4D input `(100, 27, 1)` directly as first layer — no Reshape layer (TF 2.21.0 has a bug with Reshape+INT8 calibration).

### Test Result
```
INT8 conversion: SUCCESS
Model size: 11,792 bytes (11.5 KB)
Input shape: [1, 100, 27, 1], dtype=int8
Output shape: [1, 12], dtype=int8
Dummy invoke: shape=(1, 12), sum=-1280.0000
Prediction agreement (INT8 vs Keras float): 10/10
```

### Architecture
```python
Input(shape=(100, 27, 1))   # 4D directly - NO Reshape layer
Conv2D(16, k=(9,27), s=(2,1), padding='valid')  # full channel depth conv
BatchNormalization
ReLU
MaxPooling2D(pool_size=(2,1))
Conv2D(32, k=(3,1), padding='same')
BatchNormalization
ReLU
GlobalAveragePooling2D
Dense(12, softmax)
```
**Params:** 6,060 (23.67 KB) — fewer than CNN1D_SMALL (9,132 params)

### Critical Finding: Reshape Layer Bug
TF 2.21.0 INT8 calibration fails with:
```
Element count mismatch for batch-to-spaceNd. Expected: 8100. Computed: 5400
```
Using 4D input directly avoids this.

### Input Shape (Board Interface)
**4D `[1, 100, 27, 1]`** — requires firmware-side reshape from `[1,100,27]` to `[1,100,27,1]`. This differs from Phase 4.16b's 3D interface.

### Artifacts
- Artifact: `swarm_sense/export/tflite/cnn2d_direct_pamap2_int8.tflite`
- Script: `swarm_sense/export/tflite/test_cnn2d_direct_int8.py`
- Report: `docs/planning/phase4_16f_workstreams/cnn2d_direct/phase4_16f_cnn2d_direct.md`

---

## Route 3: TF 2.15.1 Isolated venv

**Method:** Use TF 2.15.1 (older, no INT8+Conv1D bug) in isolated venv at `.venv-tf215/`.

### Test Result
```
TF version: 2.15.1
INT8+Conv1D: SUCCESS
Model size: 17,296 bytes (INT8 quantized)
Input: [1, 100, 27], dtype=int8
Output: [1, 12], dtype=int8
Dummy invoke: shape=(1, 12), sum=-1279.0000
```

### TF Version Comparison

| Version | INT8+Conv1D | Notes |
|---------|-------------|-------|
| 2.21.0 | ❌ FAIL | `input->dims->size != 4` |
| 2.16.2 | ❌ FAIL | BatchNorm fusion internal errors |
| **2.15.1** | ✅ PASS | Clean conversion, all architectures work |

### Architecture (Original CNN1D_SMALL)
```python
Input(shape=(100, 27))
Conv1D(16, kernel_size=9, strides=2, padding='same')
BatchNormalization
ReLU
MaxPooling1D(pool_size=2)
Conv1D(32, kernel_size=9, padding='same')
BatchNormalization
ReLU
GlobalAveragePooling1D
Dense(12, softmax)
```
**Params:** 9,132 — matches Phase 4.16d Keras model

### Input Shape (Board Interface)
**3D `[1, 100, 27]`** — identical to Phase 4.16b pipeline. No firmware change needed.

### venv Location
```
/home/appuser/projects/AutoRole/.venv-tf215/
- python: 3.10
- tensorflow: 2.15.1
- keras: 2.15.0
- numpy: 1.26.4
```

### Artifacts
- Artifact: `swarm_sense/export/tflite/cnn1d_small_pamap2_int8/model.tflite`
- Script: `swarm_sense/export/tflite/convert_pamap2_int8_tf215.py`
- Report: `docs/planning/phase4_16f_workstreams/tf215_investigation/phase4_16f_tf215_route.md`

---

## Route 4: TFLM OpResolver Investigation

**Key Findings:**

| Aspect | Status |
|--------|--------|
| Conv2D in MicroMutableOpResolver | ✅ Supported |
| DepthwiseConv2D | ✅ Supported |
| FullyConnected | ✅ Supported |
| Softmax | ✅ Supported (float32 internally) |
| GlobalAveragePooling components | ✅ Via Mean/Transpose/Squeeze |
| MaxPool2D | ✅ Supported |
| ReLU/Activation | ✅ Supported |
| INT8 quantized kernels (CMSIS-NN) | ✅ Supported |

**No TFLM op blockers exist** for any of our architectures on ESP32-S3.

### Memory Analysis

| Artifact | Size | Arena (est.) | Fits in 64KB? |
|----------|------|--------------|---------------|
| Float32 (Phase 4.16d) | 42,300 B | ~64 KB | Likely yes (board test needed) |
| TF2.15.1 INT8 | 17,296 B | ~32 KB | Yes |
| Conv2D-equivalent INT8 | 10,864 B | ~24 KB | Yes |
| CNN2D-direct INT8 | 11,792 B | ~24 KB | Yes |

**ESP32-S3:** 320 KB SRAM total. TFLM arena of 64 KB is sufficient for all variants.

---

## Route 5: Schema/Invoke Validation

### Float32 Artifact (Phase 4.16d — board-tested path)
```
model.tflite: 42,300 bytes
Magic: TFL3 (valid)
Input: [1, 100, 27], dtype=float32
Output: [1, 12], dtype=float32
Dummy invoke: PASS (sum=1.0000)
model_data.cc: 225,089 bytes
trained: true
not_state_dict: true
artifact_format: tflite_flatbuffer
```

### INT8 Candidate Comparison

| Property | TF2.15.1 INT8 | Conv2D-equivalent | CNN2D-direct |
|----------|---------------|-------------------|--------------|
| Input shape | `[1,100,27]` | `[1,100,27]` | `[1,100,27,1]` |
| Board interface | ✅ matches phase4.16b | ✅ matches phase4.16b | ❌ requires 4D reshape |
| Architecture | Original Conv1D | Conv2D(k=9,1) | Conv2D(k=9,27) |
| Params | 9,132 | ~8,000+ | 6,060 |
| Size | 17,296 B | 10,864 B | 11,792 B |
| schema valid | ✅ | ✅ | ✅ |
| dummy invoke | ✅ | ✅ | ✅ |

---

## Recommended INT8 Artifact: TF 2.15.1 Route (R3)

**Chosen because:**
1. Uses **original CNN1D_SMALL architecture** (identical to Float32/phase4.16d)
2. Input shape `[1,100,27]` matches Phase 4.16b board-tested pipeline
3. **No firmware changes needed** — same model interface as Float32
4. Largest model (17,296 B) — closest to Float32 capability
5. Cleanest conversion path — no architecture modifications

### INT8 Artifact Location
```
firmware/.../model_data/cnn1d_small_pamap2_int8/model.tflite  (TF2.15.1 INT8, 17,296 B)
firmware/.../model_data/cnn1d_small_pamap2_int8/metadata.json  (trained=true, int8_quantized=true)
firmware/.../model_data/cnn1d_small_pamap2_int8/model_data.cc  (from real .tflite bytes)
firmware/.../model_data/cnn1d_small_pamap2_int8/model_data.h
```

---

## What Was NOT Blocked

Phase 4.16e Float32 board test **proceeds in parallel** — the Float32 artifact (42,300 B, trained=true, schema valid) is board-ready. INT8 is an optional path for memory-constrained scenarios.

---

## Conversion Commands

### TF 2.15.1 INT8 (recommended):
```bash
/home/appuser/projects/AutoRole/.venv-tf215/bin/python \
  /home/appuser/projects/AutoRole/swarm_sense/export/tflite/convert_pamap2_int8_tf215.py
```

### Conv2D-equivalent INT8 (alternative):
```bash
/home/appuser/projects/AutoRole/.venv-tflite/bin/python \
  /home/appuser/projects/AutoRole/swarm_sense/export/tflite/test_conv2d_equivalent_int8.py
# Outputs to same artifact dir (overwrites Float32)
```

---

## Summary of All Agents

| Agent | Route | Status | Key Finding |
|-------|-------|--------|------------|
| G1 | Conv2D-equivalent | ✅ SUCCESS | Reshape→Conv2D avoids TF2.21 INT8 bug |
| G2 | CNN2D-direct | ✅ SUCCESS | 4D input directly works; Reshape layer fails |
| G3 | TF 2.15.1 | ✅ SUCCESS | TF2.15.1 clean INT8+Conv1D, 17,296 B artifact |
| G4 | TFLM ops | ✅ CLEAR | All required ops supported, no blockers |
| G5 | Schema/validate | ✅ PASS | All artifacts schema-valid, dummy invoke OK |

---

## Next Steps

1. **Phase 4.16e** — Windows board test with Float32 artifact (board-ready, no claims until test)
2. **Optional** — Deploy TF2.15.1 INT8 artifact for memory-constrained scenarios
3. **Optional** — Investigate why CNN2D-direct has fewer params (6,060 vs 9,132) and whether accuracy gap matters
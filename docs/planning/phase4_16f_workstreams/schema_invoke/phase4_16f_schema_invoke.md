# Phase 4.16f Schema/Invoke Validation

**Date**: 2026-05-04
**Agent**: Subagent G5
**Artifact**: `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/`

---

## G5.1 Float32 Artifact Validation

### Result: PASSED

| Check | Value | Status |
|-------|-------|--------|
| File size | 42,300 bytes | PASS |
| Magic bytes (raw) | `0x1c 0x00 0x00 0x00 0x54 0x46 0x4c 0x33` (TFL3 at offset 4) | PASS |
| TFLite FlatBuffer | Interpreter loads successfully | PASS |
| Input shape | `[1, 100, 27]` | PASS |
| Input dtype | `float32` | PASS |
| Output shape | `[1, 12]` | PASS |
| Output dtype | `float32` | PASS |
| Dummy invoke | output shape `(1, 12)`, sum=1.0000 | PASS |
| `metadata['trained']` | `True` | PASS |
| `metadata['artifact_format']` | `tflite_flatbuffer` | PASS |
| `metadata['not_state_dict']` | `True` | PASS |
| `model_data.cc` size | 42,300 matches file size | PASS |

**Note on magic bytes**: The file starts with a 4-byte size prefix (`0x1c 0x00 0x00 0x00` = 28), followed by `TFL3` at byte offset 4. This is a standard TFLite FlatBuffer with embedded size prefix, which TensorFlow Lite Python interpreter handles correctly.

---

## G5.2 Input Shape Strategy: 3D `[1,100,27]` vs 4D `[1,100,27,1]`

### Current Artifact: 3D `[1, 100, 27]`

The validated artifact uses a **3D input shape** (`[batch=1, timesteps=100, channels=27]`).

### TFLM Tensor Representation

For `tf.lite.Interpreter` and TFLM, a 3D tensor `[1, 100, 27]` is represented as:

| Field | Value |
|-------|-------|
| `shape` | `[1, 100, 27]` |
| `dtype` | `float32` |
| `quantization` | `(0.0, 0)` — no quantization |
| Quantization params | empty scales/zero_points |

TFLM stores this as a flat 1D buffer of 2700 `float32` values.

### 4D Variant: `[1, 100, 27, 1]`

If the model were exported with a 4D shape (for Conv2D compatibility), the representation would be:

| Field | Value |
|-------|-------|
| `shape` | `[1, 100, 27, 1]` |
| `dtype` | `float32` |

TFLM stores this as a flat 1D buffer of 2700 `float32` values — same total count, just reshaped. The 4th dimension of 1 is a no-op in terms of storage.

### Board-Tested Approach (Phase 4.16b)

Phase 4.16b Windows board test used **3D `[100, 27]`** (excluding batch) in the UART injector dry-run:
```
python tools/autorole_uart_injector.py --subject 108 --window-index 0 --model CNN1D_SMALL_PAMAP2_INT8 --dry-run
Frame: 2711 bytes, shape=[100,27]
```

Phase 4.16b confirmed the pipeline end-to-end (build -> flash -> TFLM init), blocked only by placeholder weights (all zeros). The shape `[100, 27]` was consistent between metadata, UART injector, and TFLM initialization.

### Recommendation

**Keep 3D `[1, 100, 27]`** — it is:
1. Already board-validated (pipeline proven in phase4.16b)
2. More natural for 1D convolutions (PAMAP2 is a time-series dataset)
3. Matches the metadata `input_shape: [1, 100, 27]`
4. 4D `[1, 100, 27, 1]` would require an unnecessary reshape that adds no information

---

## G5.3 Metadata Clarity for Board Deployment

### Current Metadata Assessment

| Field | Value | Clarity |
|-------|-------|---------|
| `dtype` | `float32` | Clear — matches actual tensor dtype |
| `quantization` | `none` | Clear — no quantization applied |
| `int8_quantized` | `false` | Clear — redundant with quantization but not contradictory |
| `input_scale` | `1.0` | Superfluous for float32, but harmless |
| `input_zero_point` | `0` | Superfluous for float32, but harmless |
| `output_scale` | `1.0` | Superfluous for float32, but harmless |
| `output_zero_point` | `0` | Superfluous for float32, but harmless |

### Issue: Redundant/Confusing Fields

For a **Float32 artifact**, these fields are confusing and could cause issues if INT8 artifacts are introduced later:

1. `input_scale`, `input_zero_point`, `output_scale`, `output_zero_point` — all set to float32 defaults
2. `quantization: "none"` vs `int8_quantized: false` — two fields saying the same thing

### Recommended Metadata Schema for Unambiguous Artifact Labeling

```json
{
  "model_name": "cnn1d_small_pamap2",
  "input_shape": [1, 100, 27],
  "num_classes": 12,
  "dtype": "float32",
  "quantization": "none",
  "input_scale": null,
  "input_zero_point": null,
  "output_scale": null,
  "output_zero_point": null,
  "tflite_size_bytes": 42300,
  "artifact_format": "tflite_flatbuffer",
  "not_state_dict": true,
  "trained": true,
  "val_accuracy": 0.5145,
  "int8_quantized": false,
  "weights_source": "keras",
  "generated_at": "2026-05-04"
}
```

**Key principle**: `null` for quantization parameters when `quantization: "none"` makes it unambiguous that no quantization is active, rather than using placeholder values (`1.0`, `0`) that could be mistaken for real quantization parameters.

### For INT8 Artifacts (Future)

If INT8 artifacts are introduced, the required fields would be:

```json
{
  "dtype": "int8",
  "quantization": "int8",
  "input_scale": 0.02,
  "input_zero_point": -128,
  "output_scale": 0.1,
  "output_zero_point": 0,
  "int8_quantized": true
}
```

---

## G5.4 INT8 Candidate Status

No INT8 candidate artifact was found in the current artifact directory.

The metadata explicitly records:
```
"note": "INT8+Conv1D broken in TF 2.21.0, using Float32 TFLite"
```

This aligns with the Phase 4.16d finding that INT8 quantization with Conv1D is broken in TF 2.21.0, so only Float32 is available.

---

## Summary

| Item | Status |
|------|--------|
| Float32 TFLite schema valid | PASS |
| Float32 dummy invoke | PASS |
| model_data.cc size matches | PASS |
| Input shape 3D `[1,100,27]` | Board-tested (phase4.16b pipeline) |
| Metadata quantization fields | Sufficient but could be cleaner (`null` when no quantization) |
| INT8 candidate | None (TF 2.21.0 broken for INT8+Conv1D) |

**Recommendation**: The Float32 artifact is board-ready. Metadata should be updated to use `null` for quantization parameters when `quantization: "none"` to avoid ambiguity if INT8 artifacts are introduced in future phases.

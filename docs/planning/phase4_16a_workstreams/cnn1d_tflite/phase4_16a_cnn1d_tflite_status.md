# CNN1D_SMALL TFLite Artifact Status — Phase 4.16a

## Artifact Audit Result: **NOT BOARD-READY FOR PAMAP2**

### Current Artifact Status

| Property | Value |
|----------|-------|
| Location | `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_int8/` |
| TFLite size | 9024 bytes |
| dtype | int8 quantized |
| **Input shape** | **[128, 9] — LEGACY** |
| Expected PAMAP2 shape | [100, 27] |
| Status | **LEGACY SHAPE — requires regeneration** |

### Artifact Files Present

```
cnn1d_small_int8/
├── model_data.cc   (9024 bytes, C array g_model_data[])
├── model_data.h    ( declarations: g_model_data[], g_model_data_len)
└── metadata.json   (size_bytes: 9024, quantization: int8)
```

### The Problem

The existing CNN1D_SMALL INT8 artifact was exported with input shape `[128, 9]`, which is the **legacy UCI-HAR shape** (pre-PAMAP2). The current PAMAP2 dataset uses **window_size=100, channels=27**.

- Legacy shape: `[128, 9]` (from phase4_2b / phase4_3)
- Required shape: `[100, 27]` (PAMAP2 from phase4.10 onwards)

This artifact cannot be used for PAMAP2 inference without retraining/exporting.

### What Windows Must Provide

The Windows side must generate a new artifact with:
- **Model**: CNN1D_SMALL (Conv1D 16 + Conv1D 32 + GAP + Dense)
- **Input shape**: `[100, 27]` or `[1, 100, 27]`
- **Quantization**: INT8
- **Output**: `cnn1d_small_int8_pamap2/` directory with `model_data.cc`, `model_data.h`, `metadata.json`

### Export Command (Windows)

```bash
# From swarm_sense/export/model/
source .venv-tflite/bin/activate
python export_tflite.py --config configs/cnn1d_small.yaml --out ../../firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/ --quantization int8
```

**BUT** — the existing `cnn1d_small.yaml` has `input_shape: [128, 9]`. A new YAML config or modified export with explicit PAMAP2 shape `[100, 27]` must be used.

### Files to Pull from Windows After Generation

```
firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_int8_pamap2/
├── model_data.cc   # C array of TFLite flatbuffer (~9KB)
├── model_data.h    # Declarations
├── metadata.json  # { model_name, input_shape: [100, 27], dtype: int8, ... }
└── cnn1d_small_int8_pamap2.tflite  # optional reference copy
```

### Generation Capability on This System

- `export_tflite.py` exists at `swarm_sense/export/model/export_tflite.py`
- `model_defs.py` has `build_cnn1d()` function
- BUT: TensorFlow is in `.venv-tflite` which may not be the active environment
- The existing export configs use `[128, 9]` — would need modification

**Recommendation**: Generate on Windows (TensorFlow available there per phase4_16a workstreams).

### Metadata for the Expected Artifact

When Windows generates the new artifact, metadata.json should contain:

```json
{
  "model_name": "cnn1d_small_int8_pamap2",
  "array_symbol": "g_model_data",
  "input_shape": [100, 27],
  "input_timesteps": 100,
  "input_channels": 27,
  "dtype": "int8",
  "quantization": "int8",
  "tflite_size_bytes": 9024,
  "expected_arena_kb": 64,
  "source": "phase4_16a_windows_generation",
  "params": 3880
}
```

### Arena Estimate

Based on 9024-byte TFLite flatbuffer (CNN1D_SMALL INT8):
- Arena: ~64KB is sufficient for this model size
- Well under ESP32-S3 128KB limitation

### Test Status

All tests pass locally (`tests/test_phase4_16a_cnn1d_tflite_artifact.py`):
- test_cnn1d_artifact_exists: PASS
- test_cnn1d_tflite_shape: PASS (TFLite magic bytes verified)
- test_model_data_header_if_exists: PASS
- test_pamap2_artifact_status: PASS (reports LEGACY [128,9])
- test_generation_capability: PASS

---

**Next action**: Windows agent (Subagent B or E) must generate the PAMAP2-shaped artifact using the export infrastructure.
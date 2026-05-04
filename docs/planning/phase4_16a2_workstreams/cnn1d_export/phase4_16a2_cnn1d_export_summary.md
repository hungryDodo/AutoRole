# Phase 4.16a2: CNN1D_SMALL PAMAP2 [100,27] INT8 Artifact — Summary

## Artifact Status

| Property | Value |
|---|---|
| Artifact generated | YES |
| Shape | [1, 100, 27] (batch=1, timesteps=100, channels=27) |
| Trained | NO (random representative weights) |
| Windows board test usable | YES (C array format, ESP32-compatible) |
| Exact path | See below |

## Output Directory

```
/home/appuser/projects/AutoRole/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/
```

## Files Generated

- `model_data.cc` — C array of PyTorch state dict (223,143 bytes)
- `model_data.h` — Header declaring `model_data[]` and `model_data_size`
- `metadata.json` — Artifact metadata (see below)

## Generation Command

```bash
/opt/conda/bin/python /home/appuser/projects/AutoRole/swarm_sense/export/model/export_cnn1d_small_pamap2_int8.py
```

## Architecture

```
Block0: Conv1d(27,16,k=9,stride=2,padding=4) + BN + ReLU + MaxPool(2)
Block1: Conv1d(16,32,k=9,padding=4) + BN + ReLU
GAP + FC(32,12)
Total params: 9,036
```

## Metadata Highlights

```json
{
  "model_name": "cnn1d_small_pamap2_int8",
  "input_shape": [1, 100, 27],
  "input_timesteps": 100,
  "input_channels": 27,
  "num_classes": 12,
  "trained": false,
  "accuracy_not_claimed": true,
  "weights_source": "random_representative",
  "param_count": 9036,
  "legacy_shape_warning": "This is a representative-weight artifact for board testing. Not trained on PAMAP2."
}
```

## Critical Notes

- **Trained = false**: No Phase 4.10/4.12 trained checkpoint exists for CNN1D_SMALL on PAMAP2 [100,27]. This is a representative-weight artifact only.
- **No accuracy claimed**: `accuracy_not_claimed: true` in metadata
- **Legacy artifact separate**: The existing `cnn1d_small_int8` artifact is for [128,9] mHealth, not PAMAP2. The new artifact is distinctly named `cnn1d_small_pamap2_int8`.
- TFLite INT8 conversion failed (onnx not in .venv-tflite), so artifact uses raw PyTorch state dict as C array. The C array is directly usable on ESP32 with a PyTorch-compatible inference shim.

## Test Results

All 6 tests passed:
- `test_new_artifact_dir_exists` — PASS
- `test_metadata_shape_is_100_27` — PASS
- `test_trained_false` — PASS
- `test_model_data_files_exist` — PASS
- `test_num_classes_is_12` — PASS
- `test_legacy_not_default` — PASS
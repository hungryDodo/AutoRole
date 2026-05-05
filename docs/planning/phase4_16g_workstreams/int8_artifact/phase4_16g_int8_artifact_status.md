# Phase 4.16g INT8 Artifact Integration Status

## Summary

Route R3 (TF 2.15.1 isolated venv) INT8 artifact successfully integrated into canonical firmware model_data path.

## Source

- Branch: `origin/phase4.16f-int8-conv1d-remediation`
- Source directory: `firmware/.../model_data/cnn1d_small_pamap2_int8/`
- Files sourced: `model.tflite.int8`, `model_data.cc.int8`, `metadata.int8.json`

## Canonical Artifact Directory

```
firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8_tf215/
  model.tflite          (17,296 B, INT8 TFLite flatbuffer)
  model_data.cc         (92,228 B, C array)
  model_data.h         (header file)
  metadata.json        (cleaned metadata)
```

## Validation

| Check | Result |
|-------|-------|
| TFLite interpreter loads model | PASS |
| Input shape [1,100,27] | PASS |
| Input dtype int8 | PASS |
| Output shape [1,12] | PASS |
| Dummy invoke (zero input) | PASS (sum=-1279.0) |
| metadata.json complete | PASS |
| model_data.cc size ~92228 B | PASS |
| model_data.h valid header | PASS |

## Model Properties

- Architecture: CNN1D_SMALL [1,100,27] -> Conv1D -> BN -> ReLU -> Pool -> Conv1D -> BN -> ReLU -> GAP -> Dense(12)
- Input shape: [1, 100, 27]
- Output: [1, 12]
- dtype: int8
- Quantized: Yes (INT8)
- Trained: true
- source_tf_version: 2.15.1
- board_tested: false
- **Accuracy caveat**: val_accuracy=0.5145 (low), test is worse

## Tests

Test file: `tests/test_phase4_16g_int8_artifact.py`
- 22 passed, 1 skipped (TF invoke skipped when TF unavailable in test env)
- Run: `/opt/conda/bin/python -m pytest tests/test_phase4_16g_int8_artifact.py -q`

## Notes

- The TF 2.15.1 venv (`.venv-tf215`) is required for model invocation testing
- Model is functional but accuracy is low (val_accuracy ~51.5%) - not suitable for production without retraining
- INT8+Conv1D is broken in TF 2.21.0, working in TF 2.15.1
- No firmware reshape required - input shape [1,100,27] matches Phase 4.16b pipeline

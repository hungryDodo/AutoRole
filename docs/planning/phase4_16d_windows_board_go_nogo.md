# Phase 4.16d Windows Board GO/NO-GO Decision

**Date:** 2026-05-03
**Branch:** `phase4.16d-valid-tflite-cnn1d`

## GO/NO-GO Decision

**NO-GO for trained artifact board testing**

The TFLite flatbuffer artifact is valid and convertible, but the model has **random weights**, not trained weights. Board testing with a random-weight model will not produce meaningful results.

## Rationale

### GO Conditions Met
- [x] TFLite flatbuffer artifact exists (16,344 bytes)
- [x] TFLite schema validated (interpreter can load and allocate tensors)
- [x] not_state_dict flag is true
- [x] artifact_format is tflite_flatbuffer
- [x] Firmware build path exists (CNN1D_SMALL_PAMAP2_INT8 in CMakeLists.txt)
- [x] model_data.cc generated
- [x] Input shape correct: [1, 100, 27]

### GO Conditions NOT Met
- [ ] `trained` flag is false (metadata.json has `trained: false`)
- [ ] No val_accuracy or val_f1 metrics
- [ ] No real training - random weights only
- [ ] model_data.cc in artifact directory is 27,287 bytes (placeholder), not 87,137 bytes (trained)

## Exact Windows Build Command

When trained artifact is available, Windows build command:

```powershell
# In ESP-IDF v6.0 PowerShell environment
idf.py build
```

Or with explicit target:
```powershell
idf.py -D AUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8 build
```

## Expected Logs (Current Placeholder State)

With current placeholder artifact:

```
Model Profiler Model: CNN1D_SMALL_PAMAP2_INT8
Model data directory: model_data/cnn1d_small_pamap2_int8
Model name: cnn1d_small_pamap2
Quantization: int8
MODEL_NAME=cnn1d_small_pamap2
ARTIFACT_FORMAT=TFLITE_FLATBUFFER
TRAINED=false
...
TFLite schema validation: FAIL
```

Expected logs when **trained=true**:

```
Model Profiler Model: CNN1D_SMALL_PAMAP2_INT8
Model data directory: model_data/cnn1d_small_pamap2_int8
Model name: cnn1d_small_pamap2
Quantization: int8
MODEL_NAME=cnn1d_small_pamap2
ARTIFACT_FORMAT=TFLITE_FLATBUFFER
TRAINED=true
...
TFLite schema validation: PASS
```

## What Windows Should Test (When GO)

Once `trained=true` artifact is available:

1. **Build verification**: `idf.py build` succeeds
2. **Flash verification**: `idf.py flash` completes
3. **UART output**: Check model name and TRAINED=true in logs
4. **Schema validation**: TFLite init OK (arena=64KB)
5. **Inference test**: Dry-run with shape [100, 27]

## Path Forward

1. Train Keras model (Agent A - was not completed)
2. Re-run `convert_keras_to_tflite.py` with trained checkpoint
3. Verify `trained=true` in metadata.json
4. Re-test on Windows board

## For Reference: phase4.16c Trained Artifact

`phase4.16c-trained-cnn1d-artifact` branch has a real trained artifact:
- `trained: true`
- `val_f1: 0.6401960784313725`
- `model_data.cc`: 220,541 bytes (vs current 27,287 byte placeholder)
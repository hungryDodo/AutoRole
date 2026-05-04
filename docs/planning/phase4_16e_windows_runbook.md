# Phase 4.16e Windows Runbook (Continuation from Phase 4.16b)

**Date:** 2026-05-03
**Branch:** `phase4.16d-valid-tflite-cnn1d`
**Status:** PENDING - Waiting for trained artifact

## Overview

Phase 4.16e is the continuation of the Phase 4.16b Windows board testing, specifically for the CNN1D_SMALL_PAMAP2_INT8 artifact. This runbook assumes the trained TFLite artifact will be available after Phase 4.16d's Keras training step is completed.

## Prerequisites

1. ESP-IDF v6.0 installed on Windows
2. ESP32-S3 device connected
3. Serial port identified (e.g., COM3)
4. Trained artifact with `trained=true` in metadata.json

## Phase 4.16e Steps

### Step 1: Verify Artifact Readiness

Before Windows board test, verify artifact is ready:

```bash
# On Linux (current environment)
cat firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/metadata.json | python3 -c "import sys,json; m=json.load(sys.stdin); print(f'trained={m[\"trained\"]}')"
```

Expected output: `trained=True`

### Step 2: Check Artifact Files

```bash
ls -la firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/
```

Expected files:
- `model.tflite` (~40KB+ for trained model)
- `model_data.cc` (~200KB+ for trained model)
- `model_data.h`
- `metadata.json`

### Step 3: Copy Artifact to Windows

The artifact in `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/` needs to be copied to the Windows ESP-IDF project.

### Step 4: Windows Build

On Windows PowerShell (ESP-IDF v6.0 environment):

```powershell
idf.py build
```

Expected: Build succeeds with `CNN1D_SMALL_PAMAP2_INT8` model.

### Step 5: Flash to Device

```powershell
idf.py flash
```

### Step 6: Monitor UART Output

```powershell
idf.py monitor
```

Expected key log lines:
```
Model Profiler Model: CNN1D_SMALL_PAMAP2_INT8
Model name: cnn1d_small_pamap2
Quantization: int8
MODEL_NAME=cnn1d_small_pamap2
ARTIFACT_FORMAT=TFLITE_FLATBUFFER
TRAINED=true
TFLite schema validation: PASS
TFLite init OK (arena=64KB)
```

### Step 7: Verify Inference

Board should show activity classification output (not just zeros/random).

## Currently Blocked By

1. Keras training NOT completed on Phase 4.16d
2. Agent A (Keras Training) workstream directory is empty
3. Artifact has `trained=false` with random weights

## Unblock Instructions

1. Run Keras training:
```bash
/opt/conda/envs/.venv-tflite/bin/python \
  /home/appuser/projects/AutoRole/swarm_sense/export/tflite/train_keras_cnn1d_pamap2.py
```

2. Re-run TFLite conversion:
```bash
/opt/conda/envs/.venv-tflite/bin/python \
  /home/appuser/projects/AutoRole/swarm_sense/export/tflite/convert_keras_to_tflite.py
```

3. Verify `trained=true` in metadata.json

4. Proceed with Phase 4.16e Windows testing

## Branch Context

- **Current branch:** `phase4.16d-valid-tflite-cnn1d`
- **Parent branch:** `phase4.16b-windows-int8-board` (already tested placeholder)
- **Trained artifact branch:** `phase4.16c-trained-cnn1d-artifact` has real trained model

## Comparison: phase4.16c vs Current

| Item | phase4.16c | phase4.16d (current) |
|------|------------|---------------------|
| trained | true | false |
| val_f1 | 0.6402 | null |
| model_data.cc size | 220,541 bytes | 27,287 bytes |
| Board test status | Not tested | Placeholder tested |

## Next Actions

1. Merge or cherry-pick trained artifact from `phase4.16c` into current branch
2. Or re-train and convert
3. Then proceed with Phase 4.16e Windows testing
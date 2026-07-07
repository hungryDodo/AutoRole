# Phase 4.16b Windows GO/NO-GO Decision

**Date:** 2026-05-04
**Branch:** `phase4.16a2-pamap2-cnn1d-artifact`

---

## GO/NO-GO: NO-GO

**Reason**: CNN1D_SMALL_PAMAP2_INT8 artifact not generated.

---

## Conditions for GO

All conditions must be met before Windows board test:

| # | Condition | Status |
|---|-----------|--------|
| 1 | `cnn1d_small_pamap2_int8/metadata.json` exists with `input_timesteps: 100`, `input_channels: 27` | NOT MET |
| 2 | `model_data.cc` exists in `cnn1d_small_pamap2_int8/` (~9KB) | NOT MET |
| 3 | Firmware CMakeLists.txt includes `CNN1D_SMALL_PAMAP2_INT8` model option | NOT MET |
| 4 | `esp32_model_config.yaml` updated with PAMAP2-shape model config | NOT MET |
| 5 | TFLM invoke path confirmed REAL (not stub) in firmware | UNKNOWN |
| 6 | UART injector dry-run succeeds in container | MET |

**Current GO conditions satisfied: 1/6**

---

## Exact Windows Build Command

Once artifact is generated, Windows build command:

```powershell
# Step 1: Activate ESP-IDF
cd C:\esp\esp-idf
.\export.ps1

# Step 2: Configure model for CNN1D_SMALL_PAMAP2_INT8
# (Must first add CNN1D_SMALL_PAMAP2_INT8 to CMakeLists.txt)
cd C:\Users\YourName\Documents\AutoRole\firmware\esp32s3_swarmsense
idf.py set-target esp32s3
idf.py build -DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8

# Step 3: Flash and monitor
idf.py -p COM8 flash
idf.py -p COM8 monitor
```

**Note**: The `-DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8` flag requires CMakeLists.txt to be updated first (see Missing Items below).

---

## Exact Windows UART Command

```powershell
# Dry-run first (no serial port required)
python C:\Users\YourName\Documents\AutoRole\tools\autorole_uart_injector.py `
  --subject 108 --window-index 0 --dry-run

# Real injection (requires COM8)
python C:\Users\YourName\Documents\AutoRole\tools\autorole_uart_injector.py `
  --subject 108 --window-index 0 --port COM8 --baud 115200
```

Expected UART frame for PAMAP2 [100,27]:
- Header: 11 bytes (seq + timesteps + channels + reserved)
- Payload: 100 × 27 = 2700 bytes
- Total: 2711 bytes per frame

---

## What Is Still Missing

### 1. Artifact Generation (HIGH PRIORITY — Blocker)

**On Windows with TensorFlow**:
```bash
cd C:\Users\YourName\Documents\AutoRole
# Activate TFLite environment
.\.venv-tflite\Scripts\activate
# Or with explicit python
python swarm_sense\export\model\export_tflite.py `
  --config swarm_sense\export\model\configs\cnn1d_small_pamap2.yaml `
  --out firmware\esp32s3_swarmsense\components\swarmsense_model_profiler\model_data\ `
  --quantization int8
```

**Required artifact files**:
```
firmware/.../model_data/cnn1d_small_pamap2_int8/
├── model_data.cc     # C array (~9KB)
├── model_data.h      # Declarations
└── metadata.json     # {input_timesteps:100, input_channels:27, dtype:int8}
```

### 2. CMakeLists.txt Update (HIGH PRIORITY — Blocker)

Add to `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt`:

```cmake
elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "CNN1D_SMALL_PAMAP2_INT8")
    set(MODEL_DATA_DIR "model_data/cnn1d_small_pamap2_int8")
    set(MODEL_NAME "cnn1d_small_pamap2")
    set(QUANTIZATION "int8")
```

### 3. esp32_model_config.yaml Update (MEDIUM)

Add to `swarm_sense/export/esp32_model_config.yaml`:

```yaml
  cnn1d_small_pamap2_int8:
    display_name: "CNN1D Small PAMAP2"
    quantization: int8
    input_shape: [1, 100, 27]
    output_classes: 8
    arena_size_kb: 64
    expected_invoke_ms: 40
    notes: "PAMAP2-shaped INT8 artifact for Phase 4.16b board test"
```

### 4. Kconfig.projbuild Update (MEDIUM)

Add model option to `firmware/.../Kconfig.projbuild`:
```
CNN1D_SMALL_PAMAP2_INT8 - CNN1D Small PAMAP2 INT8 (100 timesteps, 27 channels)
```

---

## Path to GO

1. **[ ] Generate artifact on Windows** (Subagent B or E)
2. **[ ] Add CMakeLists.txt model option** (Subagent D)
3. **[ ] Update esp32_model_config.yaml** (Subagent D)
4. **[ ] Validate artifact** (`tools/validate_tflite_artifact.py`)
5. **[ ] Build firmware in container** (`compileall` already clean)
6. **[ ] Flash and test on hardware** (Windows side)

---

## Summary

- **GO/NO-GO**: NO-GO
- **Blocker**: CNN1D_SMALL_PAMAP2_INT8 artifact not generated
- **Windows build command**: Requires CMakeLists.txt update first
- **Windows UART command**: Ready to use once artifact exists
- **Tests**: 5/5 passing in container
- **compileall**: Clean

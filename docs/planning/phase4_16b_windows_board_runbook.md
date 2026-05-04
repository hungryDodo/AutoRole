# Phase 4.16b Windows Board Test Runbook

**Branch:** `phase4.16a2-pamap2-cnn1d-artifact`
**Date:** 2026-05-04
**Enhanced from:** Phase 4.16a runbook

---

## Prerequisites

Before coming to Windows, verify in container:

- [ ] `compileall` passes: `/opt/conda/bin/python -m compileall swarm_sense firmware tools` → 0 errors
- [ ] Artifact exists: `firmware/.../model_data/cnn1d_small_pamap2_int8/metadata.json` → `{input_timesteps:100, input_channels:27}`
- [ ] UART injector dry-run: `python tools/autorole_uart_injector.py --subject 108 --window-index 0 --dry-run` → exit 0
- [ ] Firmware model option added: `CNN1D_SMALL_PAMAP2_INT8` in CMakeLists.txt

---

## Day 1: Single-Node Invoke, UART, PSRAM (P0)

### Step 1: Verify Artifact

On Windows, check artifact exists:
```powershell
dir C:\Users\YourName\Documents\AutoRole\firmware\esp32s3_swarmsense\components\swarmsense_model_profiler\model_data\cnn1d_small_pamap2_int8\
```

Expected files:
- `model_data.cc` (~9KB)
- `model_data.h`
- `metadata.json` with `"input_timesteps": 100, "input_channels": 27`

### Step 2: Build Firmware

```powershell
# Activate ESP-IDF
cd C:\esp\esp-idf
.\export.ps1

# Navigate to firmware
cd C:\Users\YourName\Documents\AutoRole\firmware\esp32s3_swarmsense

# Set target (first time only)
idf.py set-target esp32s3

# Build with PAMAP2 artifact
idf.py build -DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8
```

Expected build output:
- `model_data.cnn1d_small_pamap2_int8.o` linked
- No errors about shape mismatch

### Step 3: Flash

```powershell
idf.py -p COM8 flash
```

### Step 4: Monitor — Verify TFLM REAL Mode

```powershell
idf.py -p COM8 monitor
```

Look for log lines:
```
MODEL_BACKEND=TFLM_REAL
model_invoke took XX ms
arena used: XX bytes
input shape: 1 x 100 x 27
```

Expected: ~35-45ms per inference, ~64KB arena.

**FAIL indicators**:
- `MODEL_BACKEND=TFLM_STUB` — not using real TFLM
- `model_invoke took 0 ms` — stub mode
- Shape mismatch errors

### Step 5: UART Dry-Run (No Hardware Required)

```powershell
python C:\Users\YourName\Documents\AutoRole\tools\autorole_uart_injector.py `
  --subject 108 --window-index 0 --dry-run
```

Expected: Exit code 0, "Dry-run complete" message.

### Step 6: Real UART Injection

```powershell
python C:\Users\YourName\Documents\AutoRole\tools\autorole_uart_injector.py `
  --subject 108 --window-index 0 --port COM8 --baud 115200
```

Expected:
- Frame sent: 2711 bytes (11 header + 2700 payload)
- Inference result returned over UART
- No timeout or framing errors

### Step 7: PSRAM Verification

In monitor output, check:
```
PSRAM: XX bytes available
model arena allocated in PSRAM
```

ESP32-S3 should use PSRAM for tensor arena if configured.

---

## Day 2: ESP-NOW Smoke (DEFERRED — Still Stub)

### Status: DEFERRED

ESP-NOW 2-node smoke test is deferred. Prerequisites not met:
- Single-node TFLM invoke not yet confirmed
- PAMAP2 artifact not yet generated

**Will be rescheduled after Day 1 passes.**

### Deferred Steps (When Resumed)

#### Step 1: ESP-NOW Peer Setup
Configure two ESP32-S3 boards with each other's MAC addresses.

#### Step 2: 31-Byte Gossip Message Test
Board A sends `gossip_message_t` (31 bytes) to Board B.
Verify Board B receives complete 31-byte structure.

#### Step 3: Round-Trip Timing
Measure: Board A inference → ESP-NOW send → Board B receive → Board B inference.

---

## Day 3: Extended Tests (P1/P2)

Execute only after Day 1 + Day 2 (ESP-NOW) pass.

### Extended UART Tests

Test multiple subjects/windows:
```powershell
# Test subjects 101, 102, 103
for ($s in 101,102,103) {
    python tools\autorole_uart_injector.py --subject $s --window-index 0 --port COM8 --baud 115200
}
```

### Multi-Window Stress Test

Test consecutive windows:
```powershell
for ($i in 0..9) {
    python tools\autorole_uart_injector.py --subject 108 --window-index $i --port COM8
}
```

Expected: All 10 inferences complete without reset.

### Memory Profiling

In monitor, check arena usage:
```
arena used: 65536 bytes (64KB)
peak arena used: XX bytes
PSRAM used: XX bytes
```

---

## Pass/Fail Criteria

| Test | Pass | Fail |
|------|------|------|
| Firmware build | Builds without error | Shape mismatch, missing symbol |
| TFLM invoke | `MODEL_BACKEND=TFLM_REAL` in log | STUB or crash |
| Invoke latency | 35-45ms | >> 50ms or 0ms |
| UART frame [100,27] | 2711 bytes, no error | Framing error, timeout |
| UART dry-run | Exit code 0 | COM port error |
| PSRAM allocation | PSRAM used for arena | Falls back to DRAM |
| ESP-NOW 31B test | 31B arrives intact (Day 2) | Truncated/corrupt |

---

## What to Commit After Windows Test

After successful Windows board test, commit the following:

1. **Monitor screenshots** (MODEL_BACKEND=TFLM_REAL, timing measurements)
2. **UART test output** (all subjects/windows tested)
3. **Any firmware changes** as new commit on `phase4.16a2-pamap2-cnn1d-artifact`
4. **Failure logs** and diagnosis if any test failed

Example commit after successful Day 1:
```bash
git add firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/
git commit -m "feat(phase4.16b): CNN1D_SMALL_PAMAP2_INT8 board smoke - TFLM REAL, XXms latency"
```

---

## Troubleshooting

### Build Error: Unknown model `CNN1D_SMALL_PAMAP2_INT8`

CMakeLists.txt not updated. Add the model option:
```cmake
elseif(AUTOROE_MODEL_PROFILER_MODEL STREQUAL "CNN1D_SMALL_PAMAP2_INT8")
    set(MODEL_DATA_DIR "model_data/cnn1d_small_pamap2_int8")
    set(MODEL_NAME "cnn1d_small_pamap2")
    set(QUANTIZATION "int8")
```

### UART Error: COM8 not found

1. Check Device Manager for COM port number
2. Update `--port` argument to match
3. Try `--baud 460800` for higher speed

### TFLM Error: arena too small

Increase arena in Kconfig:
```
CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES=131072
```

### Inference returns all zeros

- Check input quantization scale/zero_point matches metadata.json
- Verify UART frame payload is non-zero

---

## Environment Reference

| Component | Path |
|-----------|------|
| ESP-IDF | `C:\esp\esp-idf` |
| Firmware | `C:\Users\YourName\Documents\AutoRole\firmware\esp32s3_swarmsense` |
| UART injector | `C:\Users\YourName\Documents\AutoRole\tools\autorole_uart_injector.py` |
| Artifact | `firmware\...\model_data\cnn1d_small_pamap2_int8\` |
| TFLite venv | `C:\Users\YourName\Documents\AutoRole\.venv-tflite\` |

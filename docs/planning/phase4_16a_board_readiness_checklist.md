# Phase 4.16a Board Readiness Checklist

**Date:** 2026-05-04
**Branch:** `phase4.16a-preboard-hardening`
**Next Test:** Phase 4.16b single-node invoke on ESP32-S3

---

## Pre-Windows Checklist (MUST complete before coming to Windows)

- [ ] 1. CNN1D_SMALL [100, 27] artifact generated on Windows
  - Location: `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_int8_pamap2/`
  - Files: `model_data.cc`, `model_data.h`, `metadata.json`
  - Verify: `input_shape: [100, 27]` in metadata.json

- [ ] 2. Firmware compiles in container (compileall pass)
  ```bash
  /opt/conda/bin/python -m compileall swarm_sense firmware tools 2>&1 | grep -i error | head -5
  ```

- [ ] 3. Phase 4.16a tests pass
  ```bash
  /opt/conda/bin/python -m pytest tests/test_phase4_16a*.py -q --tb=no 2>&1 | tail -5
  ```

---

## Day 1: Single-Node Invoke (P0)

### Step 1: Build
```powershell
cd C:\esp\esp-idf
.\export.ps1
cd C:\Users\YourName\Documents\AutoRole\firmware\esp32s3_swarmsense
idf.py set-target esp32s3
idf.py build
```

**Pass:** Build completes without error.
**Fail:** Compilation error — check sdkconfig and model_data files.

### Step 2: Flash
```powershell
idf.py -p COM8 flash
idf.py -p COM8 monitor
```

**Pass:** Flash succeeds, monitor shows boot logs.
**Fail:** Flash fails — check COM port, USB drivers.

### Step 3: Verify TFLM Invoke
Look for log lines:
```
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_INIT_OK input_bytes=... output_bytes=...
MODEL_PROFILER_RESULT invoke_us=... arena_bytes=65536
MODEL_BACKEND=TFLM_REAL
```

**Pass:** `MODEL_BACKEND=TFLM_REAL` visible in monitor output.
**Fail:** `MODEL_BACKEND=STUB` or no model output — artifact not loaded or wrong shape.

### Step 4: UART Dry-Run
```bash
/opt/conda/bin/python tools/autorole_uart_injector.py \
  --subject 108 --window-index 0 --dry-run --port COM8
```

**Pass:** Dry-run succeeds without COM error.
**Fail:** COM8 not found — check UART cable and port.

### Step 5: Real UART Injection
```bash
/opt/conda/bin/python tools/autorole_uart_injector.py \
  --subject 108 --window-index 0 --port COM8 --baud 115200
```

**Pass:** Inference completes, result returned over UART.
**Fail:** Timeout, reset, or wrong output — check model shape matches data.

---

## Day 2: PSRAM Arena Measurement (P1)

### Step 1: Check Arena Usage
From `MODEL_PROFILER_RESULT` log:
```
arena_bytes=65536 free_heap_before=... free_heap_after=... min_free_heap=...
```

**Pass:** Arena = 65536 bytes (64KB), min_free_heap stable.
**Fail:** Arena overflow or heap fragmentation.

### Step 2: Record Timing
```
invoke_us=38600  # example
```

**Pass:** 35-45ms range (~38.6ms expected from Phase 4.8).
**Fail:** > 50ms — possible PSRAM issue or model size problem.

---

## Day 3: 2-Node ESP-NOW Smoke (P2) — ONLY IF TRANSPORT IMPLEMENTED

### Prerequisites
- Two ESP32-S3 boards with ESP-NOW configured
- Real ESP-NOW send/receive implemented in `swarmsense_transport.c`

### Step 1: ESP-NOW Peer Setup
Configure both boards with each other's MAC addresses.

**Pass:** Peers associated.
**Fail:** Peer association failed — check WiFi mode.

### Step 2: 31-Byte Message Test
Board A sends `gossip_message_t` (31 bytes) to Board B.

**Pass:** Board B receives complete 31B structure.
**Fail:** Truncated or corrupt message.

### Step 3: Round-Trip Timing
Measure: Board A inference → ESP-NOW send → Board B receive → Board B inference.

**Pass:** Total round-trip < 200ms.
**Fail:** Timeout or excessive latency.

---

## Pass/Fail Summary

| Day | Test | Pass Criteria |
|-----|------|---------------|
| 1 | Build | No compilation error |
| 1 | Flash | Success |
| 1 | TFLM invoke | MODEL_BACKEND=TFLM_REAL visible |
| 1 | UART dry-run | No COM error |
| 1 | UART real | Returns result, correct shape |
| 2 | PSRAM arena | 64KB arena, stable heap |
| 2 | Timing | 35-45ms per inference |
| 3 | ESP-NOW send | 31B arrives intact |
| 3 | ESP-NOW recv | Round-trip < 200ms |

---

## What to Commit After

1. Screenshots of monitor output showing `MODEL_BACKEND=TFLM_REAL`
2. Timing measurements (invoke_us from log)
3. Any firmware changes needed (as new commit)
4. Failure logs and diagnosis

**Commit message format:**
```
feat(phase4.16b): board test results from Windows session

- Single-node TFLM invoke: X.XX ms (PASS/FAIL)
- UART injection: PASS/FAIL
- PSRAM arena: XKB used
- Timing: X.XX ms per inference
```

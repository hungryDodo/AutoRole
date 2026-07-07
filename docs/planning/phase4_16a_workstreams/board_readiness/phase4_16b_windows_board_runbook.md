# Phase 4.16b Windows Board Runbook

## Prerequisites (must complete before coming to Windows)

1. [ ] CNN1D_SMALL_INT8 TFLite artifact generated and verified
2. [ ] TFLM invoke path confirmed REAL (not stub)
3. [ ] Firmware builds successfully in container (compileall pass)
4. [ ] UART injector dry-run works in container

## Day 1: Single-Node Invoke (P0)

### Step 1: Build
```powershell
cd C:\esp\esp-idf
.\export.ps1
cd C:\Users\YourName\Documents\AutoRole\firmware\esp32s3_swarmsense
idf.py set-target esp32s3
idf.py build
```

### Step 2: Flash
```powershell
idf.py -p COM8 flash
idf.py -p COM8 monitor
```

### Step 3: Verify TFLM Invoke
Look for log line containing:
```
MODEL_BACKEND=TFLM_REAL
model_invoke took XX ms
arena used: XX bytes
```

Expected: ~38.6ms per inference, 64KB arena.

### Step 4: UART Injection Test
```bash
/opt/conda/bin/python tools/autorole_uart_injector.py \
  --subject 108 --window-index 0 --dry-run --port COM8
```

Expected: Dry-run succeeds without serial port error.

### Step 5: Real UART Injection
```bash
/opt/conda/bin/python tools/autorole_uart_injector.py \
  --subject 108 --window-index 0 --port COM8 --baud 115200
```

Expected: Inference completes, result returned over UART.

## Day 2: 2-Node ESP-NOW Smoke (P1)

### Prerequisites
- Two ESP32-S3 boards with ESP-NOW configured
- CNN1D model loaded on both

### Step 1: ESP-NOW Peer Setup
Configure both boards with each other's MAC addresses.

### Step 2: 31-Byte Message Test
Board A sends gossip_message_t (31 bytes) to Board B.
Verify Board B receives complete 31B structure.

### Step 3: Round-Trip Timing
Measure time from Board A inference → ESP-NOW send → Board B receive → Board B inference.

## Day 3: CW-Gossip Comparison (if time permits)

### Test Equal-Gossip vs CW-Gossip
Configure both boards with either equal-weight or confidence-weighted gossip.
Inject artificial packet loss (e.g., 20% duty cycle).
Compare cluster F1.

## Pass/Fail Criteria

| Test | Pass | Fail |
|------|------|------|
| TFLM invoke | MODEL_BACKEND=TFLM_REAL in log | STUB or crash |
| UART dry-run | succeeds without COM error | COM8 not found |
| UART real | returns inference result | timeout/reset |
| ESP-NOW send | 31B arrives intact | truncated/corrupt |
| Invoke latency | 35-45ms range | >> 50ms |

## What to Commit After Windows Test

1. Screenshots of monitor output (MODEL_BACKEND=TFLM_REAL)
2. Timing measurements
3. Any firmware changes needed (as new commit)
4. Failure logs and diagnosis
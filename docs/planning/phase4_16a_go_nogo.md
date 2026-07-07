# Phase 4.16a GO / NO-GO Decision

**Date:** 2026-05-04
**Branch:** `phase4.16a-preboard-hardening`

---

## GO for Single-Node Invoke (Conditional)

**Prerequisite:** Windows must generate correct CNN1D_SMALL [100, 27] artifact before board test.

### What is GO

1. **Single-node TFLM invoke test**
   - Via `swarmsense_model_profiler` with `CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y`
   - Build: `idf.py build`
   - Expected: `MODEL_BACKEND=TFLM_REAL` in log, ~38.6ms per inference

2. **UART injection end-to-end**
   - `tools/autorole_uart_injector.py --subject 108 --window-index 0 --port COM8`
   - Dry-run must succeed first
   - Real injection returns inference result over UART

3. **PSRAM arena measurement**
   - `MODEL_PROFILER_RESULT` log line shows `arena_bytes=65536`
   - Verify 64KB arena is sufficient for [100, 27] input

### Build Command

```powershell
cd C:\esp\esp-idf
.\export.ps1
cd C:\Users\YourName\Documents\AutoRole\firmware\esp32s3_swarmsense
idf.py set-target esp32s3
idf.py build
```

### Invoke Command

```bash
# Dry-run first
/opt/conda/bin/python tools/autorole_uart_injector.py \
  --subject 108 --window-index 0 --dry-run --port COM8

# Real injection
/opt/conda/bin/python tools/autorole_uart_injector.py \
  --subject 108 --window-index 0 --port COM8 --baud 115200
```

---

## NO-GO for Multi-Node

**Reason:** ESP-NOW transport layer is stubbed. Multi-node firmware not implemented.

### What is Blocked

1. **2-node ESP-NOW smoke test** — `transport_send_gossip` and `transport_recv_gossip` are stubs
2. **Multi-node CW-Gossip test** — requires real ESP-NOW send/receive
3. **Role auction multi-node validation** — blocked by transport stub

### Path to Resolution

Phase 4.16c must implement:
1. Real ESP-NOW send/receive in `swarmsense_transport.c`
2. Gossip message handling (31-byte `gossip_message_t`)
3. CW-Gossip state machine on ESP32-S3
4. 2+ board real hardware test

---

## Pass/Fail Criteria

| Test | Pass | Fail |
|------|------|------|
| TFLM invoke | `MODEL_BACKEND=TFLM_REAL` in log | STUB or crash |
| UART dry-run | succeeds without COM error | COM8 not found |
| UART real | returns inference result | timeout/reset |
| Invoke latency | 35-45ms range | >> 50ms |
| PSRAM arena | 64KB arena shown in log | arena mismatch |
| ESP-NOW send | 31B arrives intact | stubbed (not implemented) |
| ESP-NOW CW-Gossip | F1 > equal-gossip at 20% loss | not implemented |

---

## What to Commit After Windows Test

1. Screenshots of monitor output (`MODEL_BACKEND=TFLM_REAL`)
2. Timing measurements (ms per inference)
3. Any firmware changes needed (as new commit)
4. Failure logs and diagnosis

---

## Next Phase

- **Phase 4.16b:** Single-node board test (GO when artifact is ready)
- **Phase 4.16c:** Multi-node ESP-NOW + CW-Gossip implementation

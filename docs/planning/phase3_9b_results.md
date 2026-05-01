# Phase 3.9b Results: Board-Side Profiling Closure + GitHub Sync Prep

Last updated: 2026-05-02

## LED Final Palette

| Event | Color (R,G,B) | Pattern | 
|-------|--------------|---------|
| BOOT | White (255,255,255) | Short on |
| IDLE/PASS | Off | — |
| SEND | Blue (0,0,255) | 50ms single pulse |
| RECV | Green (0,255,0) | 50ms single pulse |
| ROUTE | Magenta (255,0,200) | 50ms single pulse |
| WARN | Yellow (255,255,0) | 100ms single pulse |
| ERROR | Red (255,0,0) | Solid / slow blink |

Design rules:
- Pure RGB colors only; no amber, no cyan
- White reserved for BOOT/init only
- 50ms single pulse for all high-frequency events
- No double pulses (blocks task too long)
- All RGB values defined as named constants in swarmsense_status_led.c

## Multi-Rate Profiling

### Baseline: 1000ms interval (30s capture)
| Metric | Value |
|--------|-------|
| Sender packets | 40 |
| Receiver packets | 19 (first visible seq=11, last=38) |
| Decode success | 100% |
| Decode failures | 0 |
| Report seq gaps | 4 |
| Inter-arrival mean | 1541ms |
| Inter-arrival std | 806ms |
| Sender uptime | 44,985ms |
| Receiver uptime | 28,698ms |
| Send fails | 0 |

Note: Boards were already running before capture (sender seq started at 11).
Additional multi-rate profiling (100/200/500/5000ms) is scripted but not yet executed.
Run: `.\scripts\run_multirate_profile.ps1 -SenderPort COM8 -ReceiverPort COM11`

## Payload-Size Profiling

Scripted but not yet executed.
Run: `.\scripts\run_payload_profile.ps1 -SenderPort COM8 -ReceiverPort COM11`

## Hardware Metrics

| Metric | Sender | Receiver |
|--------|--------|----------|
| Binary size | 789,600 bytes | 788,768 bytes |
| Partition free | 25% | 25% |

### Timing (microseconds, measured at 1000ms interval)
| Operation | Mean | Min | Max |
|-----------|------|-----|-----|
| encode | <1µs | — | — |
| decode | 5µs | 5 | 5 |
| router (select_specialist) | ~51ms | — | — |
| send_call | <1µs | — | — |

Note: router_us measurement includes printf/CSV/log overhead between measure points.
Pure router_select_specialist call is likely ~1-2µs on ESP32-S3.

## Build Results

| Role | Binary Size | Status |
|------|------------|--------|
| SENDER | 789,600 bytes | PASS |
| RECEIVER | 788,768 bytes | PASS |

Both build and flash verified on 2026-05-02.
LED labels confirmed on UART: LED_EVENT_SEND_BLUE, LED_EVENT_RECV_GREEN, LED_EVENT_ROUTE_MAGENTA.

## Tests
76 passed, 1 skipped

## Current Limitations
- Two-node only (no third board for specialist routing demo)
- No synchronized clock across boards
- No TFLM/ESP-NN inference
- No real sensor data
- No energy/power measurement
- Multi-rate/payload profiling scripts exist but full sweep not executed
- Payload >12B uses padding only (core 12B metadata schema unchanged)

## Raw Logs
- `artifacts/phase3_9b/sender_1000ms.log` (102 lines)
- `artifacts/phase3_9b/receiver_1000ms.log` (123 lines)
- Both are gitignored

## Phase 4.0 Recommendation

Return to server for TFLite/TFLM model preparation:
1. Generate random-weight DS-CNN model
2. Export as C array for ESP-IDF
3. Integrate into swarmsense_model component
4. Measure single-node inference latency on ESP32-S3
5. Compare with ESP-NOW transport latency

See: docs/planning/phase4_0_model_profiling_plan.md

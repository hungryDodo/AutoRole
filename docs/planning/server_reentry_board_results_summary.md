# Server Reentry: ESP32-S3 Board Results Summary (Phase 3.6–3.9b)

## 1. Two-Node ESP-NOW Smoke Test

| Item | Result |
|------|--------|
| Status | **PASS** |
| Real hardware | Yes — two ESP32-S3 boards, COM8/COM11 |
| Protocol | 12-byte ESP-NOW broadcast (channel 1) |
| Decode success | 100% (64/64 packets in 65s capture) |
| Router decisions | 90 total (margin_router_v2) |
| Seq gaps | 1 (packet loss estimate: 1.54%) |
| MACs confirmed | Board A: 50:78:7D:14:49:CC, Board B: 30:ED:A0:AB:A1:84 |

---

## 2. Sender / Receiver Role Switching

| Aspect | Method |
|--------|--------|
| Mechanism | CMake cache variable `AUTOROE_NODE_ROLE` (SENDER or RECEIVER) |
| Flag | `-DAUTOROE_NODE_ROLE=SENDER` / `-DAUTOROE_ROLE_RECEIVER` |
| Implementation | Root `CMakeLists.txt` validates and caches; `main/CMakeLists.txt` interpolates into `-DAUTOROE_ROLE_${AUTOROE_NODE_ROLE}` |
| Scripts | `flash_node.ps1 -Port COM8 -Role Sender -Monitor` (single script for both roles, separate build dirs) |
| Old method (pre-3.8b) | Hardcoded `target_compile_options(... -DAUTOROE_ROLE_SENDER)` in CMakeLists.txt — required manual source edit |

---

## 3. LED Final Palette

| Event | Color (R,G,B) | Pattern |
|-------|--------------|---------|
| BOOT | White (255,255,255) | Short on |
| SEND | Blue (0,0,255) | 50ms single pulse |
| RECV | Green (0,255,0) | 50ms single pulse |
| ROUTE | Magenta (255,0,200) | 50ms single pulse |
| WARN | Yellow (255,255,0) | 100ms single pulse |
| ERROR | Red (255,0,0) | Solid / slow blink |
| IDLE/PASS | Off | — |

**Note on palette evolution:**
- Phase 3.8 (original): Blue/Green/Cyan
- Phase 3.8c (refactor): Blue/Amber/Magenta — RECV→amber, ROUTE→magenta; 12 palette tests PASS; build TBD
- Phase 3.9 (simplification): Blue/Green/White — removed amber/cyan/magenta
- Phase 3.9b (final, 2026-05-02): Blue/Green/Magenta — **final decision: pure RGB only, no amber, no cyan**

Phase 3.9b is most recent and overrides earlier variants. Build and LED labels verified via UART (`LED_EVENT_SEND_BLUE`, `LED_EVENT_RECV_GREEN`, `LED_EVENT_ROUTE_MAGENTA`).

---

## 4. 60-Second Profile Run (Phase 3.7 — Real Board Executed)

| Metric | Value |
|--------|-------|
| Duration | 64,119 ms |
| Packets received | 64 |
| Decode success | 100% (64/64) |
| Decode failures | 0 |
| Seq gaps | 1 |
| Packet loss estimate | 1.54% |
| Router decisions (total) | 90 |
| Packets/second | 1.0 |
| Inter-arrival mean | 1016.9 ms |
| Inter-arrival std | 123.1 ms |
| Inter-arrival min | 915 ms |
| Inter-arrival max | 1965 ms |
| Last seq (receiver) | 661 |
| Receiver uptime | 90,553 ms |
| delta_ms mean | -571,424 ms (unsynchronized clocks — not reliable) |

**Parser output available at:** `firmware/esp32s3_swarmsense/logs/summary.json`

---

## 5. Multi-Rate Profiling

| Aspect | Status |
|--------|--------|
| Scripted | Yes — `run_multirate_profile.ps1` exists |
| Rates defined | 100ms, 200ms, 500ms, 1000ms, 5000ms |
| Actually executed | **Only 1000ms baseline** (Phase 3.9b, ~30s capture) |
| 1000ms result | 19 packets recv (seq 11–38), 100% decode, 4 seq gaps |
| Full sweep (100/200/500/5000ms) | **NOT executed** |

---

## 6. Payload-Size Profiling

| Aspect | Status |
|--------|--------|
| Scripted | Yes — `run_payload_profile.ps1` exists |
| Actually executed | **NO** |
| Note | Payload >12B uses zero-padding only; core 12B metadata schema unchanged |

---

## 7. Heap / Stack / Timing Measurements

| Metric | Status |
|--------|--------|
| Heap real measurement | **No** — not measured with debug tool |
| Stack real measurement | **No** — not measured |
| Timing (encode/decode/router) | **Estimates + one fixed-point measurement** |
| Encode | <1 µs (estimate) |
| Decode | 5 µs (measured, constant) |
| Router (select_specialist) | ~51 ms (measured, includes printf/CSV/log overhead) |
| Pure router call | Estimated ~1–2 µs on ESP32-S3 |
| Binary size | Sender: 789,600 B; Receiver: 788,768 B (~25% partition free) |

---

## 8. Parsed vs. Raw Results

| Item | Parsed Summary | Raw UART Log |
|------|---------------|--------------|
| Phase 3.7 60s run | `logs/summary.json` (JSON) | `logs/receiver.log`, `logs/sender.log` |
| Phase 3.9b 1000ms baseline | In `phase3_9b_results.md` | `artifacts/phase3_9b/sender_1000ms.log`, `artifacts/phase3_9b/receiver_1000ms.log` |
| Multi-rate sweep | **None** (not run) | N/A |
| Payload sweep | **None** (not run) | N/A |
| Parser | `parse_profile_log.py` | — |

---

## 9. Gaps: What Was Not Done

| Gap | Status |
|-----|--------|
| Multi-rate sweep (100/200/500/5000ms) | Scripted but **not executed** |
| Full payload-size sweep | Scripted but **not executed** |
| Real heap measurement | Not done |
| Real stack measurement | Not done |
| Three-node specialist routing | Not done (no third board) |
| Synchronized clock / true one-way latency | Not done |
| TFLM/ESP-NN inference | Not done |
| Real sensor data | Not done |
| Energy/power measurement | Not done |

---

## 10. Status Matrix: Implemented vs. Build Verified vs. Real-Board Executed vs. Parsed

| Component | Implemented | Build Verified | Real-Board Executed | Parsed Summary Available |
|-----------|-------------|-----------------|---------------------|--------------------------|
| ESP-NOW transport (espnow.c) | Yes | Yes | Yes | — |
| Role switching (CMake -D) | Yes | Yes | Yes | — |
| LED subsystem (ws2812 driver) | Yes | Yes | Yes | — |
| LED palette (blue/green/magenta) | Yes (3.9b) | Yes | Yes | — |
| Two-node smoke (12-byte protocol) | Yes | Yes | Yes | — |
| CSV UART logging | Yes | Yes | Yes | Yes (phase3.7) |
| 60s profile run | Yes | Yes | Yes | Yes |
| Parse profile log | Yes | Yes | Yes | Yes |
| Multi-rate script | Yes | Yes | **No** | No |
| Payload-size script | Yes | Yes | **No** | No |
| Router split (total vs new-seq) | Yes | Yes | Yes | Yes |
| Seq gap / loss estimate | Yes | Yes | Yes | Yes |
| LED labels via UART | Yes | Yes | Yes | Yes |
| LED 12-test suite | Yes | Yes | **Not re-run after 3.9b palette** | — |

**Two known test issues:**
- `test_kconfig_gpio_default_48` and `test_kconfig_brightness_default_32` assert old Kconfig defaults (GPIO=48, brightness=32); current Kconfig is GPIO=38, brightness=64. These tests would fail if re-run.

---

## Summary

The ESP32-S3 two-node ESP-NOW stack is **real-board verified** through Phase 3.9b. Smoke test passes at 100% decode. Role switching is fully script-driven (no source edits). LED palette is finalized as blue/green/magenta on pure RGB. The 60s profile run produced a parsed JSON summary. However, the multi-rate sweep and payload-size sweep exist as scripts but were never executed on hardware. Heap/stack are estimates from build output, not real measurements. All "scripted but not executed" items remain open for Phase 4.0 or follow-on work.

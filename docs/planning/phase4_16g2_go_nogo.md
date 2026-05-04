# Phase 4.16g2 GO / NO-GO Decision

**Date:** 2026-05-04
**Branch:** `phase4.16g2-uart-rx-firmware`
**Decision:** NO-GO for Phase 4.16i real serial tests

---

## GO Criteria

| Criterion | Status | Evidence |
|-----------|--------|----------|
| Component restored | GO | `swarmsense_sensor_input` restored from `origin/phase4.16a-preboard-hardening` |
| Integration done | PARTIAL | Component on branch but UART backend is stub (returns TIMEOUT) |
| Frame contract matches | GO | Contract inherited from Phase 4.16g: magic=0x5345, dtype_flag, CRC32 |
| Host injector works | GO | Dry-runs verified: INT8=2712B, Float32=10812B |

---

## NO-GO Decision

**Reason:** UART RX firmware is a stub — `swarmsense_sensor_input.c` returns `SENSOR_INPUT_TIMEOUT` for UART backend. Real UART frame parsing with dtype-based payload handling is not implemented.

### Blocking Issues

1. **UART backend stub** — `swarmsense_sensor_input.c` line 85+: UART backend returns `SENSOR_INPUT_TIMEOUT` without reading any frames. Real serial tests cannot proceed.

2. **Phase 4.16g2_workstreams/firmware_integration/ not created** — No integration documentation.

---

## Component Status

| Component | Status | Notes |
|----------|--------|-------|
| `swarmsense_sensor_input.c` | ON BRANCH | Restored; UART backend is stub only |
| `swarmsense_sensor_input.h` | ON BRANCH | Complete header with all constants |
| `CMakeLists.txt` | ON BRANCH | Requires `driver`, `esp_timer` |
| SYNTHETIC backend | WORKING | Returns zeroed CNN1D_SMALL window |
| UART backend | STUB | Returns TIMEOUT, no frame parsing |
| HOST_REPLAY backend | DEFINED | Not implemented |

---

## Path Forward

### Required for GO

1. Implement real UART frame parsing in `swarmsense_sensor_input.c`:
   - Read 8-byte header (magic + version + dtype + seq + len)
   - Validate magic = `0x5345`
   - Determine payload length from dtype (2700 int8, 10800 float32)
   - Read payload + 4-byte CRC
   - Validate CRC32
   - Convert float32 to int8 if needed
   - Return `SENSOR_INPUT_OK` with window data

2. Write `docs/planning/phase4_16g2_workstreams/firmware_integration/phase4_16g2_firmware_integration.md`

3. Write `docs/planning/phase4_16g2_workstreams/frame_contract/phase4_16g2_uart_frame_contract.md`

### Fallback Option

If UART RX firmware cannot be fully implemented, use SYNTHETIC backend for synthetic invoke tests and document Float32 as the validated path.

---

## Decision Summary

| Path | Decision | Rationale |
|------|----------|-----------|
| Phase 4.16i real serial | **NO-GO** | UART backend is stub |
| Phase 4.16i dry-run | **GO** | Host injector verified |
| Phase 4.16i synthetic invoke | **GO** | SYNTHETIC backend works |

**Phase 4.16i is BLOCKED on real UART RX firmware implementation.**

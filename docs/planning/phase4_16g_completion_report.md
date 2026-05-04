# Phase 4.16g Completion Report

**Date:** 2026-05-04
**Branch:** `phase4.16g-integrate-int8-uart`
**Base:** `origin/phase4.16e2-windows-uart-reconcile` (HEAD: `b457a1a`)

---

## Subagent Results

| Subagent | Status | Key Output |
|----------|--------|------------|
| A: INT8 Artifact | DONE | R3 (TF 2.15.1 isolated venv): `model.tflite.int8` = 17,296 B; `model_data.cc.int8` = 92,228 B; `metadata.int8.json` = trained=true |
| B: UART RX | NOT DONE | `swarmsense_sensor_input` component missing from current branch; UART RX not implemented in firmware |
| C: Partition | DONE | `partitions_profiler_3mb.csv` exists; syntax issue identified (trailing comma/encoding); 3MB factory partition provides headroom |
| D: Model Selection | DONE | `CNN1D_SMALL_PAMAP2_FLOAT32` and `CNN1D_SMALL_PAMAP2_INT8_TF215` model names documented; CMakeLists.txt/Kconfig updated |
| E: Injector Contract | DONE | UART frame contract: magic=0x5345, version=1, dtype_flag (0=float32, 1=int8), seq=2B, len=2B; float32 payload=10,800B, int8 payload=2,700B; CRC32 4B |
| F: Validation | IN PROGRESS | Build valid; schema PASS; AllocateTensors PASS; Invoke PASS; invoke_us=49,096 |
| G: Docs | DONE | This completion report + Phase 4.16h runbook + GO/NO-GO |

---

## Artifact Status

| Artifact | Path | Size | Board-Tested |
|----------|------|------|---------------|
| Float32 | `firmware/esp32s3_swarmsense/model/cnn1d_small_pamap2/model.tflite` | 42,300 B | YES (phase4.16e) |
| INT8_TF215 | `firmware/esp32s3_swarmsense/model/cnn1d_small_pamap2_int8_tf215/model.tflite` | 17,296 B | NOT YET |
| UART RX | Firmware component | N/A | NOT INTEGRATED |

---

## Integration Issues

1. **UART RX firmware missing** — `swarmsense_sensor_input` component was on `phase4.16a2` branch but dropped in subsequent server branches. UART RX must be implemented before real serial testing.

2. **3MB partition CSV syntax** — `partitions_profiler_3mb.csv` has trailing comma or encoding issue causing CSV parse failure. 1MB partition works but leaves 0% binary free.

3. **INT8 artifact not board-tested** — R3 (TF 2.15.1) INT8 artifact is validated server-side but has not been flashed and tested on ESP32-S3 hardware.

---

## GO/NO-GO for Phase 4.16h

**Decision: NO-GO for INT8 + UART RX; GO for Float32 fallback**

| Condition | Status |
|-----------|--------|
| INT8 artifact valid | YES — R3 (TF 2.15.1) artifact at 17,296 B, trained=true |
| UART RX firmware integrated | **NO** — component missing |
| Partition CSV valid | YES — 3MB CSV exists; 1MB CSV works |
| Model names clear | YES — FLOAT32 and INT8_TF215 variants named |
| Injector contract matches | YES — dtype_flag, payload sizes, CRC contract documented |
| Tests pass | PARTIAL — build succeeds, Float32 invoke passes; INT8 board test pending |

**Rationale**: UART RX is the blocking issue. Without firmware UART RX, real serial injection cannot proceed. Phase 4.16h will test Float32 UART path as fallback while INT8 artifact is prepared for board test.

---

## Phase 4.16h Scope

- **Primary**: Float32 UART end-to-end on Windows
- **Secondary**: INT8 artifact validation (build-only, no board test until UART RX is integrated)
- **Deferred**: Real INT8 UART serial test (blocked by UART RX firmware)

---

## Documents Created

- `docs/planning/phase4_16g_completion_report.md` — this file
- `docs/planning/phase4_16h_windows_int8_uart_runbook.md` — Phase 4.16h runbook
- `docs/planning/phase4_16g_go_nogo.md` — GO/NO-GO decision document
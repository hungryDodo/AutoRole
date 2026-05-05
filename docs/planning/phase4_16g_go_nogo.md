# Phase 4.16g GO/NO-GO Decision

**Date:** 2026-05-04
**Branch:** `phase4.16g-integrate-int8-uart`

---

## Status: NO-GO (UART RX Blocked)

Phase 4.16h can proceed with **Float32 UART fallback only**. INT8 UART real serial tests are blocked until UART RX firmware is integrated.

---

## Conditions Met/Unmet

| Condition | Status | Notes |
|-----------|--------|-------|
| INT8 artifact valid | YES | R3 (TF 2.15.1): model.tflite.int8 = 17,296 B, trained=true, metadata.int8.json confirmed |
| UART RX firmware integrated | **NO** | `swarmsense_sensor_input` component missing; must be ported from phase4.16a2 |
| Partition CSV valid | YES | 3MB CSV exists; 1MB CSV works for current tests |
| Model names clear | YES | CNN1D_SMALL_PAMAP2_FLOAT32 and CNN1D_SMALL_PAMAP2_INT8_TF215 |
| Injector contract matches | YES | dtype_flag (0=float32, 1=int8), payload sizes (10,800/2,700), CRC32 contract documented |
| Tests pass | PARTIAL | Build succeeds, Float32 invoke PASS (invoke_us=49,096); INT8 board test pending |

---

## Phase 4.16h Windows Build Command (INT8)

```powershell
cd firmware/esp32s3_swarmsense
idf.py build -DAUTOROLE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8_TF215 -DPARTITION_TABLE_CSV=partitions_profiler_3mb.csv
```

---

## Phase 4.16h Windows Flash Command

```powershell
idf.py flash -p COM8 -b 921600
```

---

## Phase 4.16h Windows UART Test Command (Float32 Fallback)

```bash
# Dry-run (always available)
python tools/autorole_uart_injector.py \
    --model CNN1D_SMALL_PAMAP2_FLOAT32 \
    --payload-dtype float32 \
    --subject 108 --window-index 0 \
    --dry-run

# Real serial (requires UART RX firmware)
python tools/autorole_uart_injector.py \
    --model CNN1D_SMALL_PAMAP2_FLOAT32 \
    --payload-dtype float32 \
    --subject 108 --window-index 0 \
    --serial-port COM8 --baud 115200
```

---

## Phase 4.16h Windows INT8 UART Test Command

**BLOCKED** — requires UART RX firmware integration first.

```bash
# These commands require UART RX firmware to be integrated
python tools/autorole_uart_injector.py \
    --model CNN1D_SMALL_PAMAP2_INT8_TF215 \
    --payload-dtype int8 \
    --subject 108 --window-index 0 \
    --serial-port COM8 --baud 115200

python tools/autorole_uart_injector.py \
    --model CNN1D_SMALL_PAMAP2_INT8_TF215 \
    --payload-dtype int8 \
    --subject 108 --window-index 0 \
    --serial-port COM8 --baud 921600
```

---

## Phase 4.16h Scope (Revised)

| Test | Available | Notes |
|------|-----------|-------|
| Build INT8_TF215 | YES | `idf.py build` with INT8_TF215 model |
| Flash INT8 | YES | `idf.py flash -p COM8` |
| Synthetic invoke | YES | Schema/AllocateTensors/Invoke tests |
| INT8 dry-run | YES | No hardware required |
| INT8 real serial | **NO** | BLOCKED by missing UART RX firmware |
| Float32 real serial | **NO** | BLOCKED by missing UART RX firmware |
| Float32 fallback | YES | Available as fallback |

---

## Unblock Criteria for Phase 4.16i

To enable INT8 + UART RX real serial tests:

1. Port `swarmsense_sensor_input` component from `phase4.16a2-pamap2-cnn1d-artifact` branch
2. Add INT8 payload support (parse dtype_flag=1, accept 2,700-byte payloads)
3. Wire UART RX → TFLM input tensor copy with INT8 dequantization
4. Verify build succeeds with UART RX component
5. Test Float32 real serial before INT8 real serial

---

## Notes

- The INT8 artifact (R3/TF 2.15.1) is validated server-side and ready for board test
- The UART injector contract is clear and dry-run verified
- The blocking issue is firmware-only: UART RX must be implemented before real serial tests
- Phase 4.16h can still validate build + synthetic invoke for INT8 even without UART RX
- Float32 path remains available as fallback during INT8 + UART RX integration
# Phase 4.16g2 Start State

**Branch:** `phase4.16g2-uart-rx-firmware`
**Created from:** `origin/phase4.16g-integrate-int8-uart` (HEAD: `17187c4`)
**Date:** 2026-05-04

---

## Base Branch Results (Phase 4.16g)

### INT8 Artifact (CNN1D_SMALL_PAMAP2_INT8_TF215)
- `model.tflite` = 17,296 B INT8 TFLite
- `model_data.cc` = 92,228 B C array
- `metadata.json`: trained=true, board_tested=false, source_tf_version=2.15.1

### Float32 Artifact (board-proven, Phase 4.16e2)
- invoke_us = 49,096 µs
- schema PASS, AllocateTensors PASS, Invoke PASS

### Partition
- `partitions_profiler_3mb.csv`: 3MB app partition

### NO-GO Reason (Phase 4.16g)
- `swarmsense_sensor_input` component NOT on branch
- Real UART serial test blocked

---

## Phase 4.16g2 Objectives

1. **Restore/Implement swarmsense_sensor_input** — component found on origin/phase4.16a2, origin/phase4.13, origin/phase4.16a
2. **Integrate UART RX firmware** — parse incoming UART frames (INT8 + Float32)
3. **Match frame contract** — tools/autorole_uart_injector.py: magic=0x5345, dtype_flag, CRC32
4. **INT8 support** — payload=2700, dtype_flag=1
5. **Float32 fallback** — payload=10800, dtype_flag=0
6. **Windows Phase 4.16i runbook** — build + flash + UART E2E test steps

---

## UART Frame Contract

```
Header (8 bytes):
  magic:     uint16_t = 0x5345 ("SE")
  version:   uint16_t
  dtype:     uint8_t  (0=float32, 1=int8)
  reserved:  uint8_t
  payload_len: uint16_t (BE) = 2700 (int8) or 10800 (float32)

Payload: payload_len bytes (int8[2700] or float32[10800])

Footer (4 bytes):
  crc32: uint32_t (BE, covers header+payload)
```

**INT8 total:** 8 + 2700 + 4 = 2712 bytes
**Float32 total:** 8 + 10800 + 4 = 10812 bytes

---

## Branch Setup

```bash
git checkout -B phase4.16g2-uart-rx-firmware origin/phase4.16g-integrate-int8-uart
git push -u origin phase4.16g2-uart-rx-firmware
```

---

## Forbidden Paths

- `/home/appuser/projects/datasets`
- `/home/appuser/projects/swarm_research`
- `/home/appuser/projects/SwarmSense_clean`

## Git Rules

1. Do NOT push to `main`
2. Only push to `origin/phase4.16g2-uart-rx-firmware`
3. Do NOT force push
4. Do NOT commit build artifacts, sdkconfig, raw logs, .bin/.elf/.map
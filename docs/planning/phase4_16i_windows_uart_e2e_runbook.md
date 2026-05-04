# Phase 4.16i Windows UART E2E Runbook

**Date:** 2026-05-04
**Branch:** `phase4.16g2-uart-rx-firmware`
**Board:** ESP32-S3 (QFN56), rev v0.2, 240MHz, COM8
**Status:** PENDING — real UART RX firmware integration in progress

---

## 0. Prerequisites

### 0.1 Branch Pull

```bash
cd /home/appuser/projects/AutoRole
git fetch origin
git checkout phase4.16g2-uart-rx-firmware
git pull origin phase4.16g2-uart-rx-firmware
```

### 0.2 UART RX Firmware Status

**NOTE:** The `swarmsense_sensor_input` component is restored on this branch but UART frame parsing is currently a stub. Real serial tests require UART RX firmware to be fully implemented.

**Current status:**
- Component: PRESENT (restored from phase4.16a)
- UART backend: STUB only (returns TIMEOUT)
- Dry-run tests: CAN proceed
- Real serial tests: BLOCKED (firmware stub)

---

## 1. Build Commands (Windows)

### 1.1 Build INT8 Model (3MB Partition)

```powershell
cd firmware/esp32s3_swarmsense
idf.py build -DAUTOROLE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8_TF215 -DPARTITION_TABLE_CSV=partitions_profiler_3mb.csv
```

### 1.2 Build Float32 Model (3MB Partition)

```powershell
cd firmware/esp32s3_swarmsense
idf.py build -DAUTOROLE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_FLOAT32 -DPARTITION_TABLE_CSV=partitions_profiler_3mb.csv
```

### 1.3 Expected Build Output

```
-- Model: CNN1D_SMALL_PAMAP2_INT8_TF215
-- Model data file: model_data.cc.int8 (92,228 bytes)
-- INT8 quantization enabled
-- Partition table: partitions_profiler_3mb.csv
```

---

## 2. Flash Command (Windows)

```powershell
idf.py flash -p COM8 -b 921600
```

### 2.1 Expected Flash Output

```
esptool.py v4.x
Serial port COM8
Connecting....
Chip is ESP32-S3 (QFN56)
...
Writing at 0x00010000... (xx %)
...
SUCCESS
```

---

## 3. UART RX Test Command (Windows)

### 3.1 INT8 Test

```bash
python tools/autorole_uart_injector.py \
    --model CNN1D_SMALL_PAMAP2_INT8_TF215 \
    --payload-dtype int8 \
    --subject 108 --window-index 0 \
    --serial-port COM8 \
    --baud 921600
```

### 3.2 Float32 Test

```bash
python tools/autorole_uart_injector.py \
    --model CNN1D_SMALL_PAMAP2_FLOAT32 \
    --payload-dtype float32 \
    --subject 108 --window-index 0 \
    --serial-port COM8 \
    --baud 921600
```

---

## 4. Expected Output

### 4.1 INT8 Expected Output

```
UART TX: sending 2712 bytes (dtype=int8)
  magic=0x5345, version=1, dtype_flag=1
  seq=0, shape=[100,27], payload_len=2700
UART RX: received YYYY bytes
CRC OK
Inference complete: label=X, confidence=YY
invoke_us: XX,XXX
arena: 64KB
heap_free: XX,XXX
```

### 4.2 Float32 Expected Output

```
UART TX: sending 10812 bytes (dtype=float32)
  magic=0x5345, version=1, dtype_flag=0
  seq=0, shape=[100,27], payload_len=10800
UART RX: received YYYY bytes
CRC OK
Inference complete: label=X, confidence=YY
invoke_us: XX,XXX
arena: 64KB
heap_free: XX,XXX
```

---

## 5. GO/NO-GO Criteria

### 5.1 GO Criteria

| Criterion | Threshold |
|-----------|------------|
| Build | SUCCESS — no errors |
| Flash | SUCCESS — binary written |
| UART RX init | SUCCESS — no init errors |
| INT8 dry-run | PASS — 2712 bytes frame verified |
| Float32 dry-run | PASS — 10812 bytes frame verified |
| Real serial (INT8) | CRC OK, label != -1, invoke_us < 50,000 |
| Real serial (Float32) | CRC OK, label != -1, invoke_us < 80,000 |

### 5.2 NO-GO Criteria

| Criterion | Blocking? |
|-----------|-----------|
| Build FAIL | YES — cannot proceed |
| UART RX init FAIL | YES — firmware issue |
| CRC ERROR | YES — frame format mismatch |
| invoke_us > 100,000 | YES — severe performance issue |
| Repeated timeouts | YES — serial connection issue |

### 5.3 Decision Table

| Condition | Result |
|----------|--------|
| Component restored + Integration done + Frame contract matches + Host injector works | GO |
| Any critical path blocked | NO-GO |

---

## 6. Exact Commands Summary

### 6.1 Build (Windows)

```powershell
cd firmware/esp32s3_swarmsense
idf.py build -DAUTOROLE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8_TF215 -DPARTITION_TABLE_CSV=partitions_profiler_3mb.csv
```

### 6.2 Flash (Windows)

```powershell
idf.py flash -p COM8 -b 921600
```

### 6.3 UART RX Test INT8 (Windows)

```bash
python tools/autorole_uart_injector.py --model CNN1D_SMALL_PAMAP2_INT8_TF215 --payload-dtype int8 --subject 108 --window-index 0 --serial-port COM8 --baud 921600
```

### 6.4 UART RX Test Float32 (Windows)

```bash
python tools/autorole_uart_injector.py --model CNN1D_SMALL_PAMAP2_FLOAT32 --payload-dtype float32 --subject 108 --window-index 0 --serial-port COM8 --baud 921600
```

---

## 7. Metrics to Record

| Metric | INT8 Target | Float32 Target |
|--------|-------------|---------------|
| invoke_us | < 30,000 | < 50,000 |
| UART frame size | 2712 B | 10812 B |
| CRC | OK | OK |
| Label | 0-11 | 0-11 |
| Confidence | > 0 | > 0 |

---

## 8. Phase 4.16i Decision

**GO if:** component restored + integration done + frame contract matches + host injector works

**NO-GO if:** UART RX firmware stub blocks real serial tests

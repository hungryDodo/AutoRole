# Phase 4.16h Windows INT8 UART Runbook

**Date:** 2026-05-04
**Branch:** `phase4.16g-integrate-int8-uart`
**Board:** ESP32-S3 (QFN56), rev v0.2, 240MHz, COM8
**Status:** PENDING — UART RX firmware not yet integrated

---

## 0. Prerequisites

### 0.1 Branch Pull

```bash
cd /home/appuser/projects/AutoRole
git fetch origin
git checkout phase4.16g-integrate-int8-uart
git pull origin phase4.16g-integrate-int8-uart
```

### 0.2 UART RX Firmware Note

**IMPORTANT:** Phase 4.16h real serial tests are BLOCKED until UART RX firmware is integrated.

The `swarmsense_sensor_input` component exists on `phase4.16a2-pamap2-cnn1d-artifact` but was dropped in subsequent branches.

**Current status:**
- Dry-run tests: CAN proceed (no hardware required)
- Real serial tests: BLOCKED (firmware UART RX missing)

---

## 1. Build INT8_TF215 Model

### 1.1 Build Command (3MB Partition)

```powershell
cd firmware/esp32s3_swarmsense
idf.py build -DAUTOROLE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8_TF215 -DPARTITION_TABLE_CSV=partitions_profiler_3mb.csv
```

### 1.2 Build Command (1MB Partition Fallback)

```powershell
cd firmware/esp32s3_swarmsense
idf.py build -DAUTOROLE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8_TF215 -DPARTITION_TABLE_CSV=partitions.csv
```

### 1.3 Expected Build Output

```
-- Model: CNN1D_SMALL_PAMAP2_INT8_TF215
-- Model data file: model_data.cc.int8 (92,228 bytes)
-- INT8 quantization enabled
-- Partition table: partitions_profiler_3mb.csv
```

---

## 2. Flash Firmware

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

SUCCESS: Binary size ~1.2MB (INT8 smaller than Float32)
```

---

## 3. Monitor Expected Boot Logs

Open a second terminal and run:

```powershell
idf.py monitor -p COM8 -b 115200
```

### 3.1 Expected Schema Logs

```
MODEL_NAME=cnn1d_small_pamap2_int8_tf215
MODEL_DTYPE=int8
MODEL_INPUT_SHAPE=100x27
TRAINED=true
TFLITE_SCHEMA_VERSION=3
MODEL_BACKEND=TFLM_REAL
```

### 3.2 Expected Runtime Logs

```
TFLM initialized
Arena: 64KB
Heap free: XX,XXX bytes
INT8 quantization: scale=%.6f, zero_point=%d
```

---

## 4. Synthetic Invoke Test (No Serial)

### 4.1 Run Synthetic Invoke

Connect to board and trigger synthetic inference:

```powershell
idf.py monitor -p COM8 -b 115200
# Type: invoke
```

### 4.2 Expected Output

```
SCHEMA: PASS
AllocateTensors: PASS
Invoke: PASS
invoke_us: XX,XXX
arena: 64KB
heap_free: XX,XXX
MODEL_NAME: cnn1d_small_pamap2_int8_tf215
MODEL_DTYPE: int8
```

### 4.3 INT8 vs Float32 Comparison

| Metric | Float32 (phase4.16e) | INT8_TF215 (phase4.16h) |
|--------|---------------------|-------------------------|
| invoke_us | 49,096 | Expected ~20,000-30,000 |
| arena | 64KB | 64KB |
| model size | 42,300 B | 17,296 B (59% reduction) |
| quantization | none | int8 with scale/zero_point |

---

## 5. UART Injector Dry-Run Test

### 5.1 Float32 Dry-Run

```bash
python tools/autorole_uart_injector.py \
    --model CNN1D_SMALL_PAMAP2_FLOAT32 \
    --payload-dtype float32 \
    --subject 108 --window-index 0 \
    --dry-run
```

**Expected:**
```
Dry run: frame would be 10812 bytes
  model=CNN1D_SMALL_PAMAP2_FLOAT32, dtype=float32
  magic=0x5345, version=1, dtype_flag=0
  seq=0, shape=[100,27]
  payload_len=10800
```

### 5.2 INT8 Dry-Run

```bash
python tools/autorole_uart_injector.py \
    --model CNN1D_SMALL_PAMAP2_INT8_TF215 \
    --payload-dtype int8 \
    --subject 108 --window-index 0 \
    --dry-run
```

**Expected:**
```
Dry run: frame would be 2712 bytes
  model=CNN1D_SMALL_PAMAP2_INT8_TF215, dtype=int8
  magic=0x5345, version=1, dtype_flag=1
  seq=0, shape=[100,27]
  payload_len=2700
```

---

## 6. UART Real Serial Test (BLOCKED)

**WARNING:** Real serial tests require UART RX firmware to be integrated into the firmware.

### 6.1 If UART RX is Integrated

#### Test at 115200 baud:

```bash
python tools/autorole_uart_injector.py \
    --model CNN1D_SMALL_PAMAP2_INT8_TF215 \
    --payload-dtype int8 \
    --subject 108 --window-index 0 \
    --serial-port COM8 \
    --baud 115200
```

#### Test at 921600 baud:

```bash
python tools/autorole_uart_injector.py \
    --model CNN1D_SMALL_PAMAP2_INT8_TF215 \
    --payload-dtype int8 \
    --subject 108 --window-index 0 \
    --serial-port COM8 \
    --baud 921600
```

#### Expected UART Response:

```
UART RX: received 2712 bytes
CRC OK
Inference complete: label=X, confidence=YY
invoke_us: XX,XXX
UART_CRC: OK
E2E latency: XXXms
```

### 6.2 If UART RX Not Integrated

**Skip real serial tests. Fall back to Float32 synthetic invoke only.**

---

## 7. Optional: Float32 Fallback Test

If INT8 UART tests fail, verify Float32 path is still working:

### 7.1 Build Float32

```powershell
cd firmware/esp32s3_swarmsense
idf.py build -DAUTOROLE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_FLOAT32
idf.py flash -p COM8
```

### 7.2 Monitor Float32 Schema

```
MODEL_NAME=cnn1d_small_pamap2_float32
MODEL_DTYPE=float32
MODEL_INPUT_SHAPE=100x27
TRAINED=true
TFLITE_SCHEMA_VERSION=3
MODEL_BACKEND=TFLM_REAL
```

### 7.3 Float32 UART Real Serial (if UART RX integrated)

```bash
python tools/autorole_uart_injector.py \
    --model CNN1D_SMALL_PAMAP2_FLOAT32 \
    --payload-dtype float32 \
    --subject 108 --window-index 0 \
    --serial-port COM8 \
    --baud 115200
```

---

## 8. Metrics to Record

### 8.1 Build Metrics

| Metric | Value |
|--------|-------|
| Build | SUCCESS/FAIL |
| Binary size | ~1.2MB (INT8 smaller than Float32) |
| Partition free | XX% (3MB partition should have ~60% free) |

### 8.2 Schema Metrics

| Metric | Value |
|--------|-------|
| schema | PASS/FAIL |
| AllocateTensors | PASS/FAIL |
| Invoke | PASS/FAIL |
| MODEL_NAME | cnn1d_small_pamap2_int8_tf215 |
| MODEL_DTYPE | int8 |
| MODEL_INPUT_SHAPE | 100x27 |
| TRAINED | true |
| TFLITE_SCHEMA_VERSION | 3 |
| MODEL_BACKEND | TFLM_REAL |

### 8.3 Runtime Metrics

| Metric | Float32 (phase4.16e) | INT8_TF215 (target) |
|--------|---------------------|-------------------|
| invoke_us | 49,096 | < 30,000 |
| arena | 64KB | 64KB |
| heap_free | ~120KB | ~120KB |
| quantization | none | int8 |

### 8.4 UART Metrics (if RX integrated)

| Metric | 115200 baud | 921600 baud |
|--------|-------------|-------------|
| UART_CRC | OK/FAIL | OK/FAIL |
| E2E latency | XXXms | XXXms |
| failures | 0 | 0 |
| timeouts | 0 | 0 |

---

## 9. Test Checklist

- [ ] Pull branch `phase4.16g-integrate-int8-uart`
- [ ] Build INT8_TF215 with 3MB partition
- [ ] Flash to COM8
- [ ] Monitor schema logs (PASS)
- [ ] Run synthetic invoke (PASS)
- [ ] Record invoke_us, arena, heap_free
- [ ] INT8 dry-run (2,712 bytes expected)
- [ ] Float32 dry-run (10,812 bytes expected)
- [ ] Real serial test at 115200 (if UART RX integrated)
- [ ] Real serial test at 921600 (if UART RX integrated)
- [ ] Float32 fallback test (optional)

---

## 10. Expected Phase 4.16h Result Summary

| Test | Status (if UART RX integrated) | Status (if UART RX missing) |
|------|-------------------------------|------------------------------|
| Build INT8 | PASS | PASS |
| Flash | PASS | PASS |
| Schema | PASS | PASS |
| Synthetic invoke | PASS | PASS |
| INT8 dry-run | PASS | PASS |
| Float32 dry-run | PASS | PASS |
| Real serial 115200 | PASS | SKIP |
| Real serial 921600 | PASS | SKIP |
| Float32 fallback | PASS | PASS |

---

## 11. Phase 4.16i Next Steps

1. **Integrate UART RX firmware** — port `swarmsense_sensor_input` from `phase4.16a2` branch
2. **Board test INT8 artifact** — flash INT8_TF215 and run real serial tests
3. **Validate INT8 accuracy** — compare INT8 predictions vs Float32 predictions on same inputs
4. **Measure UART E2E latency** — record end-to-end latency for INT8 at both baud rates
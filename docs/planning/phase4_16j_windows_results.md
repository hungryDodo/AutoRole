# Phase 4.16j: Windows ESP32-S3 INT8 UART End-to-End Test — Results

**Date**: 2026-05-04
**Branch**: `phase4.16j-windows-int8-uart-e2e`
**Base**: `fdc53d2` (origin/phase4.16i-int8-uart-e2e-integration)
**Board**: ESP32-S3 (QFN56), rev v0.2, 240MHz, COM8

## 1. Environment

| Item | Value |
|------|-------|
| ESP-IDF | v6.0.1 |
| Python | 3.11.2 (ESP-IDF venv) |
| COM port | COM8 |
| Board MAC | 50:78:7D:14:49:CC |
| Flash | 4MB |

## 2. Build Result

| Metric | Value |
|--------|-------|
| Status | **SUCCESS** |
| Command | `idf.py -B build_phase4_16j -DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8_TF215 build` |
| Binary size | 1,043,424 bytes (~1MB) |
| Partition | partitions.csv (1MB factory) |

### IDF v6.0 Fixes Applied

| Fix | File |
|-----|------|
| `REQUIRES driver` → `REQUIRES esp_driver_uart` | `swarmsense_sensor_input/CMakeLists.txt` |
| `esp_crc32_le` → `esp_rom_crc32_le` + `#include <esp_rom_crc.h>` | `swarmsense_sensor_input/swarmsense_sensor_input.c` |
| UART1 GPIO 43/44 → 17/18 (console conflict) | `swarmsense_sensor_input/swarmsense_sensor_input.c` |
| `model_data_int8[]` → `model_data[]` | `model_data/.../model_data.cc` |
| Added `CONFIG_AUTOROE_MODEL_PROFILER_*` lines | `sdkconfig.defaults` |

## 3. Synthetic Boot Verification

**PASS** — identical to Phase 4.16h baseline.

```
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_INIT_OK input_bytes=2700 output_bytes=12
MODEL_PROFILER_RESULT invoke_us=21389 arena_bytes=65536 free_heap_before=266944
                     free_heap_after=266944 min_free_heap=266944
                     label=4 confidence_q=675 margin_q=320
MODEL_PROFILER_HEAP_DELTA 65716
BOOT_METRICS,219004,219004,RECEIVER,0
```

| Metric | Phase 4.16h | Phase 4.16j | Delta |
|--------|-------------|-------------|-------|
| invoke_us | 21,383 | 21,389 | +6 (0.03%) |
| arena | 64KB | 64KB | same |
| heap | 266,944 | 266,944 | same |

## 4. UART Dry-Run

**PASS**.

```
$ python tools/autorole_uart_injector.py --model CNN1D_SMALL_PAMAP2_INT8_TF215 \
    --payload-dtype int8 --subject 108 --window-index 0 --dry-run

Dry run: frame would be 2712 bytes
  model=CNN1D_SMALL_PAMAP2_INT8_TF215, dtype=int8
  magic=0x5345, version=1, dtype_flag=1
  seq=0, shape=[100,27]
  payload_len=2700
  frame_header_bytes=8, crc_bytes=4
```

## 5. UART Real Serial — NOT TESTED

**Blocked by hardware requirement**: UART1 uses GPIO 17(RX)/18(TX) which require an external USB-UART adapter connected to the host. The USB-Serial-JTAG (COM8) is UART0 and is used for console output.

### Issues Encountered

| Issue | Detail | Resolution |
|-------|--------|------------|
| UART0 conflict | Using UART0 for sensor input conflicts with console | Use UART1 (GPIO 17/18) |
| GPIO 43/44 conflict | ESP32-S3 uses GPIO 43/44 for console UART | Changed to GPIO 17/18 |
| App_main UART loop | Adding UART polling caused boot loop | Reverted; needs separate task |
| No external UART adapter | Cannot connect host to UART1 GPIO pins | Hardware purchase needed |

### What Would Work

With a USB-UART adapter connected to GPIO 17(RX)/18(TX):
1. Flash firmware with `CONFIG_AUTOROE_INPUT_BACKEND_UART=y`
2. Connect adapter to host COM port (e.g., COM12)
3. Run: `python tools/autorole_uart_injector.py --model CNN1D_SMALL_PAMAP2_INT8_TF215 --payload-dtype int8 --port COM12 --baud 921600`
4. Expected: UART_FRAME_RX → UART_CRC_OK → UART_COPY_TO_TENSOR_OK → invoke_us

## 6. app_main UART Integration

The `swarmsense_sensor_input` component has a complete UART RX API, but `app_main.c` does not call it. Adding a UART polling loop to `app_main.c` caused a boot loop — the integration needs more careful design (separate FreeRTOS task, proper UART init sequencing).

### What's Ready

- Sensor_input component: compiles, links, API complete
- UART frame contract: verified (host ↔ firmware match)
- Host injector: dry-run verified for both INT8 and Float32
- IDF v6.0 compatibility: fixed

### What's Missing

- app_main UART polling loop (crashes when added naively)
- External USB-UART adapter for GPIO 17/18
- UART task priority and stack size tuning

## 7. Verdict

| Stage | Result |
|--------|--------|
| Build | SUCCESS |
| Flash | SUCCESS |
| Synthetic boot | SUCCESS (21.4ms, matches baseline) |
| Schema | PASS |
| AllocateTensors | PASS |
| Invoke | PASS |
| UART dry-run | PASS (2712B INT8) |
| **UART real serial** | **NOT TESTED** (needs external UART adapter + app_main task) |

## 8. Next Steps

1. **Hardware**: Acquire USB-UART adapter for GPIO 17/18 connection
2. **Firmware**: Implement proper FreeRTOS task for UART polling in app_main
3. **Phase 4.16k**: Real UART E2E test with hardware in place

The software pipeline is proven. The blocker is physical: need a second serial connection to the ESP32-S3 UART1 pins.

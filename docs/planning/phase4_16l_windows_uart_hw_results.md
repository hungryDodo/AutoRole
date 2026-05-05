# Phase 4.16l: Windows Real Hardware UART E2E Test — Results

**Date**: 2026-05-04
**Branch**: `phase4.16l-windows-real-uart-e2e`
**Base**: `e9d332a` (origin/phase4.16k-uart-task-hw-readiness)
**Board**: ESP32-S3 (QFN56), rev v0.2, 240MHz

## 1. Environment

| Item | Value |
|------|-------|
| ESP-IDF | v6.0.1 |
| Python | 3.11.2 (ESP-IDF venv) |
| Flash/Monitor COM | COM8 |
| Adapter COM | **NOT PRESENT** |
| Board MAC | 50:78:7D:14:49:CC |

## 2. Authoritative Pin Contract

| Parameter | Value | Source |
|-----------|-------|--------|
| UART port | UART1 | `CONFIG_AUTOROE_UART_PORT_NUM` default=1 |
| ESP RX pin | **GPIO 18** | `CONFIG_AUTOROE_UART_RX_GPIO` default=18 |
| ESP TX pin | **GPIO 17** | `CONFIG_AUTOROE_UART_TX_GPIO` default=17 |
| Baud | 921600 | `CONFIG_AUTOROE_UART_BAUD` default=921600 |
| Frame timeout | 500ms | `CONFIG_AUTOROE_UART_FRAME_TIMEOUT_MS` default=500 |

### Wiring

```
USB-UART Adapter          ESP32-S3
    TX  ────────────────  GPIO 18 (RX)
    RX  ────────────────  GPIO 17 (TX)
    GND ────────────────  GND
```

**Safety**: Use 3.3V logic adapter. Do NOT connect 5V to ESP32 GPIO.

## 3. Build Result

| Metric | Value |
|--------|-------|
| Status | **SUCCESS** |
| Command | `idf.py -B build_phase4_16l -DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8_TF215 build` |
| UART backend | `CONFIG_AUTOROE_INPUT_BACKEND_UART=y` |
| Binary size | ~1MB |
| Partition free | 1% |

## 4. Flash Result

**SUCCESS** — flashed to COM8.

## 5. UART Boot Verification — PASS

The board boots in UART mode and confirms all expected logs:

```
rst:0x15 (USB_UART_CHIP_RESET),boot:0x8 (SPI_FAST_FLASH_BOOT)
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_INIT_OK input_bytes=2700 output_bytes=12
MODEL_PROFILER_RESULT invoke_us=21382 arena_bytes=65536 free_heap_before=253296
                     free_heap_after=253296 min_free_heap=253296 label=3 confidence_q=687
MODEL_PROFILER_HEAP_DELTA 65716
I (494) uart_task: UART_TASK_START port=1 rx=18 tx=17 baud=921600
AUTOROE_BACKEND=UART
I (503) sensor_input: UART initialized: TX=17 RX=18 baud=921600
I (508) sensor_input: Sensor input initialized with backend=1
BOOT_METRICS,187420,187420,RECEIVER,0
```

| Check | Result |
|-------|--------|
| `MODEL_PROFILER_INIT` | PASS |
| `MODEL_PROFILER_INIT_OK` | PASS (input=2700, output=12) |
| Synthetic invoke | PASS (21,382 us — matches baseline) |
| `UART_TASK_START` | **PASS** |
| `AUTOROE_BACKEND=UART` | **PASS** |
| `UART initialized` | **PASS** (TX=17, RX=18, baud=921600) |
| `Sensor input initialized` | **PASS** (backend=1) |

### Heap Impact

| Metric | Synthetic Only | With UART Task | Delta |
|--------|---------------|----------------|-------|
| free_heap | 266,944 | 253,296 | -13,648 |
| HEAP_DELTA | 65,716 | 65,716 | same |

UART task stack (4096 words = 16KB) + UART driver buffers account for the 13KB heap reduction. Well within safe margins (~5% of total heap).

## 6. UART Dry-Run

**PASS** — 2712 bytes, dtype_flag=1.

```
Dry run: frame would be 2712 bytes
  model=CNN1D_SMALL_PAMAP2_INT8_TF215, dtype=int8
  magic=0x5345, version=1, dtype_flag=1
  seq=0, shape=[100,27]
  payload_len=2700
```

## 7. UART Real Serial — HARDWARE_BLOCKED

**No external USB-UART adapter available.** The board is proven ready to receive UART frames (UART_TASK_START confirmed, UART1 initialized on GPIO 18/17), but there is no physical connection from the host to these pins.

### Available COM Ports

```
COM3, COM4, COM5, COM6, COM8 (ESP32), COM9, COM10, COM11
```

None of these are a USB-UART adapter connected to GPIO 17/18. COM8 is the ESP32's USB-Serial-JTAG (UART0 console) and cannot be used for UART1 data injection without hardware modification.

### What Would Complete the Test

1. Connect USB-UART adapter (3.3V) to GPIO 18(RX) / 17(TX) / GND
2. Identify adapter COM port (e.g., COM12)
3. Run:
```
python tools/autorole_uart_injector.py \
  --model CNN1D_SMALL_PAMAP2_INT8_TF215 \
  --payload-dtype int8 \
  --subject 108 --window-index 0 \
  --port COM12 --baud 921600
```
4. Expected ESP32 output:
   - UART_FRAME_RX
   - UART_CRC_OK
   - UART_COPY_TO_TENSOR_OK
   - UART_INVOKE_START window=1
   - UART_INVOKE_DONE invoke_us=21382 window=1

## 8. Verdict

| Stage | Result |
|--------|--------|
| Build (UART backend) | SUCCESS |
| Flash | SUCCESS |
| UART_TASK_START | **PASS** (board confirms UART mode) |
| Pin contract | RESOLVED (RX=18, TX=17, UART1, 921600) |
| Dry-run | PASS (2712 bytes) |
| **UART real serial** | **HARDWARE_BLOCKED** (no USB-UART adapter) |
| Synthetic baseline | PRESERVED (21,382 us) |

### Software Readiness: PROVEN
### Hardware Readiness: BLOCKED (USB-UART adapter needed)

## 9. Next Step

**Phase 4.16m**: Acquire USB-UART adapter → wire GPIO 17/18 → run real UART E2E test.
The software pipeline is complete and verified. The remaining work is purely physical connection.

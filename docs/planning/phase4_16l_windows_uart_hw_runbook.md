# Phase 4.16l: Windows ESP32-S3 Real UART E2E Hardware Runbook

**Date**: 2026-05-04
**Prerequisite**: Phase 4.16k UART task + pin contract completed
**Branch**: `phase4.16k-uart-task-hw-readiness`

## 1. Required Hardware

| Item | Purpose |
|------|---------|
| ESP32-S3 DevKit | Board under test |
| USB-UART adapter (3.3V logic) | Data injection path |
| Jumper wires (female-female) | Connect adapter to ESP32 pins |
| USB-C cable | Flash/monitor via COM8 |

**Important**: Use a 3.3V USB-UART adapter. Do NOT connect 5V logic to ESP32 pins — it will damage the board.

## 2. Pin Contract

| Signal | ESP32-S3 Pin | USB-UART Adapter | Wire Color (typical) |
|--------|-------------|------------------|---------------------|
| UART RX (data in) | GPIO 18 | TX | Yellow/Orange |
| UART TX (ack out) | GPIO 17 | RX | Green/Blue |
| GND | GND | GND | Black |

### Wiring Diagram

```
USB-UART Adapter          ESP32-S3
    TX  ────────────────  GPIO 18 (RX)
    RX  ────────────────  GPIO 17 (TX)
    GND ────────────────  GND
```

### Pin Configuration (Kconfig)

All pin settings are configurable via `idf.py menuconfig`:
- AutoRole Configuration → UART port number (default: 1)
- AutoRole Configuration → UART RX GPIO pin (default: 18)
- AutoRole Configuration → UART TX GPIO pin (default: 17)
- AutoRole Configuration → UART baud rate (default: 921600)

### 2.1 Build Prerequisites — Windows SDKConfig

**IMPORTANT**: On Windows (or any fresh clone), `sdkconfig.h` is generated fresh from `sdkconfig.defaults`. If `CONFIG_AUTOROE_UART_BAUD` is not defined in `sdkconfig.defaults`, the build will fail with an undefined reference to `CONFIG_AUTOROE_UART_BAUD`.

Verify `sdkconfig.defaults` contains:
```
CONFIG_AUTOROE_INPUT_BACKEND_UART=n
CONFIG_AUTOROE_UART_PORT_NUM=1
CONFIG_AUTOROE_UART_RX_GPIO=18
CONFIG_AUTOROE_UART_TX_GPIO=17
CONFIG_AUTOROE_UART_BAUD=921600
```

If building without the UART backend defaults, enable them in `idf.py menuconfig` under AutoRole Configuration before building.

## 3. Software Setup

### Flash/Monitor Port

- **COM8**: USB-Serial-JTAG (integrated on ESP32-S3)
- Used for: flashing, console output, ESP-NOW

### Data Injection Port

- **Adapter COM port** (e.g., COM12): USB-UART adapter
- Used for: sending PAMAP2 windows to UART1

### Step-by-Step

1. **Build firmware with UART backend**:
```bash
cd firmware/esp32s3_swarmsense
idf.py -B build_phase4_16l_uart \
  -DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8_TF215 \
  build
```

Enable UART backend (via menuconfig or sdkconfig.defaults):
```
CONFIG_AUTOROE_INPUT_BACKEND_UART=y
```

2. **Flash firmware**:
```bash
idf.py -B build_phase4_16l_uart -p COM8 flash
```

3. **Start monitor (optional, observe console)**:
```bash
idf.py -B build_phase4_16l_uart -p COM8 monitor
```
Expected: `AUTOROE_BACKEND=UART`, `UART_TASK_START`, then waiting for frames.

4. **Exit monitor** before running injector (Ctrl+]).

5. **Run UART injector on adapter port**:
```bash
python tools/autorole_uart_injector.py \
  --model CNN1D_SMALL_PAMAP2_INT8_TF215 \
  --payload-dtype int8 \
  --subject 108 --window-index 0 \
  --port COM12 --baud 921600
```

Replace `COM12` with actual adapter COM port number.

6. **Expected ESP32 console output (on COM8 monitor)**:
```
UART_FRAME_RX len=2712
UART_DTYPE=int8 shape=100x27 payload=2700
UART_CRC_OK
UART_COPY_TO_TENSOR_OK
UART_INVOKE_START window=1
UART_INVOKE_DONE invoke_us=21389 window=1
```

7. **Expected host injector output**:
```
Sent 2712 bytes on COM12 at 921600 baud
  model=CNN1D_SMALL_PAMAP2_INT8_TF215, dtype=int8
  ESP: UART_INVOKE_DONE invoke_us=21389 window=1
  parsed: {'invoke_us': 21389}
```

## 4. Baud Rate Test Matrix

| Baud | INT8 Frame Time | Expected E2E | Notes |
|------|----------------|--------------|-------|
| 115200 | ~235ms | ~260ms | Smoke test only |
| 921600 | ~29ms | ~55ms | Recommended |
| 1500000 | ~18ms | ~44ms | Optional |
| 2000000 | ~14ms | ~40ms | Optional, may be unstable |

E2E ≈ frame_transfer_time + invoke_us (21.4ms) + overhead (~5ms)

## 5. Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| No `UART_FRAME_RX` | Wrong port or pins | Check wiring, verify adapter COM port |
| CRC mismatch | Baud mismatch or noise | Match baud on both sides, check GND |
| Timeout on host | ESP32 not responding | Check `UART_TASK_START` in console, verify GPIO config |
| Port busy | Monitor still open on adapter port | Close monitor, use separate COM for flash vs data |
| `uart_param_config` error | GPIO conflict with console | Change UART port or RX/TX pins in Kconfig |

## 6. Metrics to Record

- invoke_us per window
- CRC pass/fail count
- Timeout count
- Heap before/after
- E2E latency (time from host send to invoke done)

# Phase 4.14 UART Board Readiness

## Current State of UART Injection Pipeline

The Phase 4.13 UART injection infrastructure is built and ready. Phase 4.14 hardens it and prepares for the next Windows board session.

### Component Status

| Component | Location | Status |
|-----------|----------|--------|
| Sensor Input C Module | `firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/` | Built |
| UART Wire Format Header | `firmware/esp32s3_swarmsense/components/swarmsense_sensor_input/include/swarmsense_sensor_input_input.h` | Validated |
| Host Injector | `tools/autorole_uart_injector.py` | Functional |
| PAMAP2 Dataset Parser | `swarm_sense/datasets/parsers/pamap2.py` | Available |

### Frame Format Validation

**Confirmed: 2711 bytes per frame for CNN1D [100, 27]**

Wire format breakdown:
```
magic(2) + version(1) + seq(2) + len(2) + payload(2700) + crc(4) = 2711 bytes
```

Header constants in `swarmsense_sensor_input.h`:
- `UART_FRAME_MAGIC = 0x5345` ('SE')
- `UART_FRAME_VERSION = 0x01`
- `CNN1D_SMALL_TIMESTEPS = 100`
- `CNN1D_SMALL_CHANNELS = 27`
- `INPUT_BACKEND_SYNTHETIC = 0` (default)

## Dry-Run Demo Command

```bash
# Test frame packing with real PAMAP2 subject 108 data (no serial port needed)
python tools/autorole_uart_injector.py --subject 108 --window-index 0 --demo-subject 108

# Basic dry-run (dummy zeros)
python tools/autorole_uart_injector.py --subject 108 --window-index 0 --dry-run

# Write frame to file
python tools/autorole_uart_injector.py --subject 108 --window-index 0 --dry-run --out-file frame_108_w0.bin
```

Expected output for `--demo-subject 108`:
```
DEMO subject 108 window 0:
  frame_size=2711 bytes (expected 2711)
  magic=0x5345, version=1
  model_id=1, seq=0, shape=[100,27]
  payload_len=2700
  payload_stats: min=-XX, max=XX, mean=XX.XX
  dry_run: use --port to send for real
```

## Windows Board Session Checklist

### From Phase 4.13 Runbook (Steps 1-7)

- [ ] **Step 1**: Git checkout `phase4.13-real-sensor-loso-hardening` (or later branch with UART support)
- [ ] **Step 2**: Build CNN1D firmware with `idf.py set-target esp32s3 && idf.py build`
- [ ] **Step 3**: Enable UART backend in sdkconfig: `CONFIG_AUTOROLE_INPUT_BACKEND_UART=y`, rebuild
- [ ] **Step 4**: Flash board: `idf.py -p COM8 flash monitor` (replace COM8 with actual port)
- [ ] **Step 5**: Verify SYNTHETIC baseline - expect `inference_time_us=38615 arena_kb=62`
- [ ] **Step 6**: Run host injector dry-run first, then with real serial
- [ ] **Step 7**: Capture inference time, arena usage, UART round-trip metrics

### Phase 4.14 New Checklist Items

- [ ] **Step 8**: Run injector with `--demo-subject 108` to verify frame size = 2711 bytes
- [ ] **Step 9**: Confirm no hardcoded COM ports in any flashed firmware (use parameterized port)
- [ ] **Step 10**: Test with real PAMAP2 subject 108 window 0: `python tools/autorole_uart_injector.py --subject 108 --window-index 0 --port COM8`
- [ ] **Step 11**: Capture ESP32 log output showing `CNN1D_INFER: inference_time_us=XXXXX arena_kb=XX`
- [ ] **Step 12**: Run multiple windows (0-9) to verify sequential inference works
- [ ] **Step 13**: Parse ESP32 response using `parse_esp32_response()` logic

## Pass/Fail Criteria

### PASS Criteria

- [ ] Firmware builds without errors on ESP32-S3
- [ ] SYNTHETIC backend baseline inference works (~38,615 us, <64 KB arena)
- [ ] UART frame received with correct magic (0x5345)
- [ ] Frame size confirmed = 2711 bytes for CNN1D [100, 27]
- [ ] Payload correctly interpreted (not all zeros unless input is zeros)
- [ ] Inference completes without watchdog reset
- [ ] No crashes over 10+ sequential window inferences

### FAIL Criteria

- [ ] Build errors
- [ ] SYNTHETIC inference fails or time > 50,000 us
- [ ] UART framing errors (magic mismatch, CRC fail)
- [ ] Frame size != 2711
- [ ] Board resets or crashes during injection
- [ ] Inference time > 50,000 us (marginal pass) or > 100,000 us (hard fail)

## What to Push After Session

After successful board session, commit and push:

1. **Updated test results** in `docs/planning/phase4_14_workstreams/firmware_uart/` if any measurements differ from expected
2. **Any sdkconfig changes** for UART backend enablement
3. **Performance numbers** captured during session (inference time, arena usage, UART round-trip)
4. **Updated runbook** with actual COM port and any deviations from checklist

Branch naming: `phase4.14-uart-board-session` (create from current branch)

```bash
git checkout -b phase4.14-uart-board-session
git add firmware/esp32s3_swarmsense/sdkconfig ...
git commit -m "docs(phase4.14): record UART board session results"
git push origin phase4.14-uart-board-session
```
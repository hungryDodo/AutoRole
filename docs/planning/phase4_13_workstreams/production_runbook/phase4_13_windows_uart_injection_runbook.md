# Phase 4.13 Windows UART Injection Board Session Runbook

## Session Goals
1. Verify CNN1D_SMALL_INT8 firmware works on real Windows hardware
2. Test UART injection path with real PAMAP2 sensor data
3. Capture baseline performance numbers for production deployment

## Prerequisites
- ESP32-S3 board with CNN1D_SMALL_INT8 firmware flashed
- Serial connection (USB-UART) to board
- Host PC running Windows with Python 3.10+
- Autorole repository checked out on `phase4.13-real-sensor-loso-hardening` branch

## Step 1: Git Checkout
```
cd C:\path\to\AutoRole
git checkout phase4.13-real-sensor-loso-hardening
git pull origin phase4.13-real-sensor-loso-hardening
```

## Step 2: Build CNN1D Firmware
```
cd firmware/esp32s3_swarmsense
# In ESP-IDF environment:
get_idf
idf.py set-target esp32s3
idf.py build
```

## Step 3: Build UART Input Backend (optional - for UART injection test)
```
# Add to sdkconfig:
CONFIG_AUTOROLE_INPUT_BACKEND_UART=y

idf.py build
```

## Step 4: Flash Board
```
idf.py -p COM8 flash monitor
```
Replace COM8 with actual COM port.

## Step 5: Verify Baseline (SYNTHETIC input)
Expected log output:
```
I (1234) CNN1D_INFER: inference_time_us=38615 arena_kb=62
I (1235) CNN1D_INFER: label=5 confidence=0.92 margin=0.31
```

## Step 6: Host UART Injector Test
```
# Dry run first:
python tools/autorole_uart_injector.py --subject 108 --window-index 0 --dry-run

# Then with serial:
python tools/autorole_uart_injector.py --subject 108 --window-index 0 --port COM8 --baud 921600
```

## Step 7: Capture Results
Expected:
- Inference time: ~38,615 us
- Arena used: < 64 KB
- UART frame round-trip: measure with host injector timestamps

## Pass/Fail Criteria

### PASS Criteria
- [ ] Firmware builds without errors
- [ ] CNN1D baseline inference works (SYNTHETIC mode)
- [ ] UART injection received and processed
- [ ] Inference time < 50,000 us
- [ ] No crashes or watchdog resets

### FAIL Criteria
- [ ] Build errors
- [ ] SYNTHETIC inference fails
- [ ] UART framing errors
- [ ] Inference time > 50,000 us
- [ ] Board resets or crashes

## What to Push After Session
After successful Windows session:
1. Push any firmware fixes to `phase4.13-real-sensor-loso-hardening`
2. Update runbook with actual COM port and timing numbers
3. Document any failures in Phase 4.13 completion report
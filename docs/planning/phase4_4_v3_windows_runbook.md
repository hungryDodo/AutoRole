# Windows Phase 4.5 Runbook v3

**Phase**: 4.5 AutoRole Windows ESP32-S3 Execution
**Date**: 2026-05-02
**Target**: Windows 10/11 with ESP-IDF 5.x and ESP32-S3

---

## Overview

This runbook covers the workflow for executing AutoRole Phase 4.5 on Windows with ESP32-S3 hardware. It includes INT8 model export, flash commands, monitoring, and role switching procedures.

---

## Prerequisites

### Software Requirements
- Windows 10/11 (64-bit)
- ESP-IDF 5.x installed (via ESP-IDF Windows Installer)
- Python 3.10+ with virtual environment
- USB driver for ESP32-S3 (CP210x or CH340)
- Git for Windows

### Hardware Requirements
- ESP32-S3 development board (e.g., ESP32-S3-DevKitC-1)
- USB-C cable for programming and monitoring
- JTAG debugger (optional, for hardware tracing)

### Environment Setup
```powershell
# Activate ESP-IDF environment
C:\Espressif\esp-idf-v5.x\export.ps1

# Or via ESP-IDF CMD shortcut
esp-idf cmd

# Verify ESP-IDF
idf.py --version
# Expected: v5.x.x
```

---

## INT8 Model Export on Windows

### Step 1: Generate Role Head Candidates

```powershell
# From AutoRole project root
cd C:\Projects\AutoRole

# Generate INT8 candidates for all role heads
python -m swarm_sense.export.generate_candidates `
    --arch cnn1d,dscnn `
    --dtype int8 `
    --output models\int8_candidates

# Expected output: model_store/int8_candidates/*.tflite
```

### Step 2: Profile Candidates

```powershell
# Profile INT8 models on ESP32-S3
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 `
    flash monitor `
    --baud 921600 `
    --model-config models\int8_candidates\model_config.yaml

# Monitor output shows:
# - Inference latency per role
# - SRAM usage
# - Flash consumption
```

### Step 3: Select Best Role Heads

```powershell
# Analyze profiling results
python -m swarm_sense.export.score_model_profile `
    --input C:\Projects\AutoRole\models\int8_candidates\profile_results.csv `
    --output C:\Projects\AutoRole\models\selected_heads

# Selection criteria:
# - Latency < 50ms per inference
# - SRAM usage < 100KB
# - Flash per head < 50KB
```

---

## Flash and Monitor Commands

### Full Flash Procedure

```powershell
# Clean build
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 clean

# Configure for AutoRole v3
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 set-target esp32s3
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 menuconfig
# Navigate: SwarmSense -> AutoRole v3 -> Enable

# Build and flash factory image
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 `
    -D PARTITIONS=partitions_autorole.csv `
    flash

# Flash model partitions separately
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 `
    -D PARTITIONS=partitions_autorole.csv `
    bootloader
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 `
    -D PARTITIONS=partitions_autorole.csv `
    partition_table
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 `
    -D PARTITIONS=partitions_autorole.csv `
    app
```

### Monitor Serial Output

```powershell
# Open serial monitor
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 monitor

# With timestamp
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 monitor --timestamp

# Save log to file
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 monitor 2>&1 | Tee-Object -FilePath autorole_log.txt

# Exit monitor: Ctrl+]
```

### Flash from Specific Offset (Dual Partition)

```powershell
# Flash to role_heads partition (offset 0x110000)
esptool.py -D PORT=COM3 write_flash `
    0x110000 models\selected_heads\role_head_0.bin `
    0x120000 models\selected_heads\role_head_1.bin `
    0x130000 models\selected_heads\role_head_2.bin

# Verify flash contents
esptool.py -D PORT=COM3 read_flash 0x110000 0x100000 flash_dump.bin
```

---

## Role Switching Workflow

### Role Architecture Overview

AutoRole v3 supports 6 perception roles:
- Role 0: HAR_HAND — Hand IMU (channels 0-8)
- Role 1: HAR_CHEST — Chest IMU (channels 9-17)
- Role 2: HAR_ANKLE — Ankle IMU (channels 18-26)
- Role 3: MOTOR_NORMAL — Normal motor state
- Role 4: MOTOR_FAULT_DETECT — Fault detection
- Role 5: MOTOR_DIAGNOSTIC — Diagnostic mode

### Role Switching via ESP-NOW

```powershell
# Send role switch command from host
python -m swarm_sense.protocols.role_protocol `
    --action switch `
    --role HAR_CHEST `
    --target-esp 24:0A:C4:02:00:00

# Response from ESP32-S3:
# [ROLE] Switching to HAR_CHEST (0x01)
# [ROLE] Loading role head from flash offset 0x120000
# [ROLE] Ready in 23ms
```

### Role Monitoring

```powershell
# Monitor role status LED
# Green: Normal operation
# Blue: Role switching in progress
# White: Routing active
# Amber: Warning
# Red: Fault detected

# Query current role
idf.py -D PORT=COM3 monitor | Select-String "Current role"

# Expected output:
# [ROLE] Current role: HAR_CHEST (active for 15s)
# [ROLE] SRAM usage: 87KB / 128KB
# [ROLE] Inference rate: 10 Hz
```

---

## Troubleshooting

### Flash Verification Fails

```powershell
# Check COM port
python -m esptool --port COM3 chip_id

# Erase flash and retry
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 erase_flash

# Re-flash
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 flash
```

### Model Load Failures

```powershell
# Check flash contents
esptool.py -D PORT=COM3 read_flash 0x100000 0x1000 partition_table.bin

# Verify model checksum
idf.py -D PORT=COM3 monitor | Select-String "checksum"

# Manually re-flash model
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 write_flash `
    0x100000 models\backbone\backbone_v1.bin
```

### Serial Monitor Garbled Output

```powershell
# Check baud rate
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 monitor -D MONITOR_BAUD=115200

# Try different baud
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 monitor -D MONITOR_BAUD=921600
```

### ESP-IDF Build Errors

```powershell
# Clean and rebuild
idf.py -D IDF_TARGET=esp32s3 fullclean
idf.py -D IDF_TARGET=esp32s3 reconfigure

# Update ESP-IDF
cd C:\Espressif\esp-idf-v5.x
git pull
git submodule update --init --recursive

# Re-install Python deps
pip install -r C:\Espressif\esp-idf-v5.x\requirements.txt
```

---

## Performance Benchmarks

### Expected Performance (ESP32-S3 @ 240MHz)

| Metric | Target | Measured |
|--------|--------|----------|
| Single inference | <50ms | TBD |
| Role switch | <30ms | TBD |
| SRAM usage (idle) | <80KB | TBD |
| SRAM usage (peak) | <120KB | TBD |
| Flash per role head | <50KB | TBD |
| Backbone size | <300KB | TBD |

### Monitoring Commands

```powershell
# Get memory stats
idf.py -D PORT=COM3 monitor | Select-String "SRAM"

# Get inference timing
idf.py -D PORT=COM3 monitor | Select-String "inference_ms"

# Get role head status
idf.py -D PORT=COM3 monitor | Select-String "role_head"
```

---

## Reference Commands

### Build Only
```powershell
idf.py -D IDF_TARGET=esp32s3 build
```

### Build and Flash
```powershell
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 build flash
```

### Build, Flash, and Monitor
```powershell
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 build flash monitor
```

### Partition Table
```powershell
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 partition_table
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 partition_table display
```

### Bootloader Only
```powershell
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 bootloader
```

### App Only
```powershell
idf.py -D PORT=COM3 -D IDF_TARGET=esp32s3 app
```

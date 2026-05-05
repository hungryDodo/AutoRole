# Phase 4.22B: Windows CW-Gossip Board Runbook

**Date**: 2026-05-05
**Prerequisite**: Phase 4.22A CW-Gossip firmware integration completed
**Branch**: `feature/phase4_22a_server_cw_gossip_firmware_integration-g_docs_hygiene`

## 1. Required Hardware

| Item | Purpose |
|------|---------|
| 2x ESP32-S3 DevKitC | Sender board (COM8), Receiver board (COM11) |
| USB-C cables x2 | Flash/monitor via USB-Serial-JTAG |
| (Optional) USB-UART adapter | Cross-connect TX/RX for loopback verification |

## 2. Hardware Setup

```
  ESP32-S3 #1 (Sender)        ESP32-S3 #2 (Receiver)
  [USB-C to PC]               [USB-C to PC]
  COM8 (flash/monitor)        COM11 (flash/monitor)
  GPIO 43 (ESP-NOW TX)       GPIO 43 (ESP-NOW RX)
  GPIO 44 (ESP-NOW RX)        GPIO 44 (ESP-NOW TX)
  GND (shared)               GND (shared)
```

**Note**: ESP-NOW uses onboard antenna. Wire GND between boards for signal reference.

**Alternative loopback test** (verify UART independently):
```
  USB-UART Adapter (3.3V)    ESP32-S3 #1
  TX  -------------------->  GPIO 18 (UART RX)
  RX  <--------------------  GPIO 17 (UART TX)
  GND -------------------->  GND
```

## 3. Software Setup

### Step 1: Build Firmware (both boards, same build)

```bash
cd firmware/esp32s3_swarmsense
idf.py -B build_cw_gossip \
  -DCONFIG_AUTOROE_ENABLE_CW_GOSSIP=y \
  -DCONFIG_AUTOROE_ESP_NOW=y \
  build
```

Expected output:
```
Project build complete. Output artifacts:
  build_cw_gossip/autorole.bin
  build_cw_gossip/partition_table/partition-table.csv
```

### Step 2: Flash Sender Board

```bash
idf.py -B build_cw_gossip -p COM8 flash
```

Expected output:
```
esptool.py v4.x
Serial port COM8
Connecting...
Detecting chip type... ESP32-S3
Chip is ESP32-S3
Flashing...
Writing...
Hash of data verified.
Leaving...
```

### Step 3: Flash Receiver Board

```bash
idf.py -B build_cw_gossip -p COM11 flash
```

### Step 4: Monitor Sender (COM8)

```bash
idf.py -B build_cw_gossip -p COM8 monitor
```

Expected sender console output:
```
I (xxx) AUTOROE CW_GOSSIP: role=gossip_sender
I (xxx) AUTOROE CW_GOSSIP: espnow_init ok
I (xxx) AUTOROE ESP_NOW: esp_now_send ret=0
CW_GOSSIP_SEND: seq=1 peer=AA:BB:CC:DD:EE:FF
```

### Step 5: Monitor Receiver (COM11) — separate terminal

```bash
idf.py -B build_cw_gossip -p COM11 monitor
```

Expected receiver console output:
```
I (xxx) AUTOROE CW_GOSSIP: role=gossip_receiver
I (xxx) AUTOROE CW_GOSSIP: espnow_init ok
I (xxx) AUTOROE ESP_NOW: esp_now_recv_cb called
CW_GOSSIP_RECV: seq=1 from=AA:BB:CC:DD:EE:FF
CW_GOSSIP_UPDATE: updating own model hash
DECISION_LOG: accepted peer role=aggregator
```

## 4. PASS Criteria

| Criterion | Expected |
|-----------|----------|
| Both boards flash successfully | No errors during flash |
| Sender logs `CW_GOSSIP_SEND` | Confirm ESP-NOW send initiated |
| Receiver logs `CW_GOSSIP_RECV` | Confirm packet received |
| Receiver logs `CW_GOSSIP_UPDATE` | Confirm state updated |
| Decision log exists | DECISION_LOG line present |
| No ESP-NOW ret=-3 | `esp_now_send ret=-3` NOT present |
| No stack overflow | `Guru Meditation` or `stack overflow` NOT present |

## 5. NOT PASS Conditions

The runbook is NOT PASS if ANY of the following are true:

| Condition | Description |
|-----------|-------------|
| Build only | Only compiled, did not flash boards |
| Flash only | Flashed but did not monitor/logs |
| Loopback only | Tested UART loopback, not ESP-NOW |
| Simulation only | Used host simulation, not real boards |

## 6. Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| `esp_now_send ret=-3` | Peer not registered or bad channel | Re-init ESP-NOW, verify peer MAC |
| `esp_now_send ret=-2` | Peer is busy | Retry after delay |
| No `CW_GOSSIP_RECV` | Sender not started or range issue | Move boards closer, check GPIO |
| Stack overflow | Task stack too small | Increase `CONFIG_ESP_TASK_STACK_SIZE` |
| Flash errors | USB enumeration issue | Try different USB port/cable |
| Monitor disconnected | Auto-refresh timeout | Re-run monitor command |

## 7. Metrics to Record

- esp_now_send return code per send
- CW_GOSSIP_SEND count
- CW_GOSSIP_RECV count
- CW_GOSSIP_UPDATE count
- Decision log entries
- Heap free before/after gossip round

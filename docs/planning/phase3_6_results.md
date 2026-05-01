# Phase 3.6 Results: Real ESP32-S3 Two-Node ESP-NOW Metadata Smoke

Last updated: 2026-05-01

## Objective

Replace mock transport with real ESP-NOW transport on ESP32-S3, verify two-node wireless metadata exchange using the 12-byte protocol, and confirm router decision on received data.

## Hardware

| Board | Role | COM Ports | MAC |
|-------|------|-----------|-----|
| Board A | Sender | COM8 (USB), COM9 (UART) | 50:78:7D:14:49:CC |
| Board B | Receiver | COM10 (USB), COM11 (UART) | 30:ED:A0:AB:A1:84 |

## Components Created

### swarmsense_transport_espnow.c
- Real ESP-NOW transport using broadcast peer FF:FF:FF:FF:FF:FF
- WiFi STA mode, channel 1, NVS flash init
- 8-entry receive queue with FreeRTOS mutex
- ESP-IDF v6.0 callback signatures (`esp_now_send_info_t*`)
- Full API: init/send/recv/poll/get_stats/deinit/reset_stats

### app_main.c
- Role selection via compile-time `#define`: AUTOROE_ROLE_SENDER or AUTOROE_ROLE_RECEIVER
- Sender: generates synthetic metadata (node_id, label, confidence, margin, seq_id, timestamp) every 1000ms
- Receiver: receives ESP-NOW packets, decodes, builds 3-node message array, runs margin_router_v2, prints PASS

### PowerShell Scripts
- `scripts/list_ports.ps1` - enumerate COM ports
- `scripts/flash_sender.ps1` - flash sender firmware
- `scripts/flash_receiver.ps1` - flash receiver firmware
- `scripts/monitor.ps1` - serial monitor

## Build & Flash

```bash
# Sender (Board A)
cd firmware/esp32s3_swarmsense
idf.py set-target esp32s3
idf.py build
idf.py -p COM8 flash

# Receiver (Board B) - modify main/CMakeLists.txt to add:
# target_compile_options(${COMPONENT_LIB} PRIVATE -DAUTOROE_ROLE_RECEIVER)
idf.py set-target esp32s3
idf.py build
idf.py -p COM11 flash
```

## Test Results

### ESP-NOW Communication: PASS

Sender (COM8) output:
```
I swarmsense: SEND seq=1155 label=3 conf=800 margin=512 len=12
I swarmsense: SEND seq=1156 label=4 conf=800 margin=512 len=12
I swarmsense: SEND seq=1157 label=5 conf=800 margin=512 len=12
```

Receiver (COM11) output:
```
I swarmsense: RECV #15 node=0 label=1 conf=800 margin=512 seq=1147 len=12
I swarmsense: ROUTER selected_node=0 (remote=0 local=1 placeholder=2)
I swarmsense: STATS recv=15 decode_ok=15 router=15 sent=0 dropped=0
I swarmsense: RECV #16 node=0 label=2 conf=800 margin=512 seq=1148 len=12
I swarmsense: ROUTER selected_node=0 (remote=0 local=1 placeholder=2)
I swarmsense: STATS recv=16 decode_ok=16 router=16 sent=0 dropped=0
```

### Verification Checklist

- [x] ESP-NOW init OK on both boards
- [x] Board MAC printed
- [x] Role displayed (SENDER / RECEIVER)
- [x] Sender broadcasts 12-byte metadata every 1000ms
- [x] Receiver decodes 12-byte protocol (100% decode_ok)
- [x] Router selects specialist node (margin_router_v2)
- [x] PASS message printed on receiver
- [x] Send/recv/drop stats tracked
- [x] No hardcoded COM ports in scripts
- [x] No build artifacts in git

## Issues Resolved

1. **CFLAGS in idf_component_register**: ESP-IDF doesn't support CFLAGS keyword. Fixed by using `target_compile_options()` after registration.
2. **ESP-IDF v6.0 callback signature**: `esp_now_register_send_cb` expects `void (*)(const esp_now_send_info_t*, esp_now_send_status_t)` not `uint8_t*`.
3. **cmake PATH**: Correct cmake version is 4.0.3, not 3.30.5.

## Binary Sizes

- Sender binary: 0xb9870 bytes (759,920 bytes), 28% free in 1MB partition
- Receiver binary: 0xb92d0 bytes (758,480 bytes), 28% free in 1MB partition

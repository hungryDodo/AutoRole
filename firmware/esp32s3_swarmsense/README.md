# ESP32-S3 SwarmSense Firmware

ESP-IDF firmware for two-node ESP-NOW metadata smoke test (Phase 3.6).

## Components

### swarmsense_router
- margin_router_v2 fixed-point specialist selection
- API: `swarmsense_select_specialist()`

### swarmsense_protocol
- 12-byte metadata encode/decode for ESP-NOW
- Fields: node_id(1) + predicted_label(1) + confidence_q(2) + margin_q(2) + seq_id(2) + timestamp_ms(4)

### swarmsense_model
- Stub model: rotates labels, returns deterministic confidence/margin
- Real TFLM integration deferred to Phase 3.4+

### swarmsense_transport
- Mock transport: `swarmsense_transport.c` (ring buffer, host testing)
- ESP-NOW transport: `swarmsense_transport_espnow.c` (broadcast, mutex queue)

## Build & Flash

Requires ESP-IDF v6.0.1. Use `run_idf.py` wrapper in repo root to bypass MSYSTEM check in Git Bash.

### Sender (Board A)

```bash
cd firmware/esp32s3_swarmsense
idf.py set-target esp32s3
idf.py build
idf.py -p COM8 flash
```

### Receiver (Board B)

Edit `main/CMakeLists.txt`: change `-DAUTOROE_ROLE_RECEIVER` to `-DAUTOROE_ROLE_RECEIVER` (already set by default in current config), or remove it to build sender.

```bash
idf.py set-target esp32s3
idf.py build
idf.py -p COM11 flash
```

### Role Selection

In `main/CMakeLists.txt`, use `target_compile_options`:
```cmake
# Sender (default - no flag needed, or explicit):
target_compile_options(${COMPONENT_LIB} PRIVATE -DAUTOROE_ROLE_SENDER)

# Receiver:
target_compile_options(${COMPONENT_LIB} PRIVATE -DAUTOROE_ROLE_RECEIVER)
```

## Monitor

```bash
idf.py -p COM8 monitor   # Sender
idf.py -p COM11 monitor  # Receiver
```

## PowerShell Scripts

- `scripts/list_ports.ps1` — enumerate COM ports
- `scripts/flash_sender.ps1 -Port COM8` — flash sender
- `scripts/flash_receiver.ps1 -Port COM11` — flash receiver
- `scripts/monitor.ps1 -Port COM8` — serial monitor

## Expected Output

### Sender
```
I swarmsense: === SwarmSense ESP-NOW Two-Node Smoke ===
I swarmsense: Role: SENDER
I swarmsense: Board MAC: 50:78:7D:14:49:CC
I swarmsense: SEND seq=0 label=0 conf=800 margin=512 len=12
```

### Receiver
```
I swarmsense: === SwarmSense ESP-NOW Two-Node Smoke ===
I swarmsense: Role: RECEIVER
I swarmsense: Board MAC: 30:ED:A0:AB:A1:84
I swarmsense: RECV #1 node=0 label=0 conf=800 margin=512 seq=0 len=12
I swarmsense: ROUTER selected_node=0 (remote=0 local=1 placeholder=2)
I swarmsense: *** PASS — ESP-NOW metadata smoke test succeeded ***
```

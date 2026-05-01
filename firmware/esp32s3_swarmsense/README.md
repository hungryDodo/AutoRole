# ESP32-S3 SwarmSense Firmware

ESP-IDF firmware for two-node ESP-NOW metadata exchange and profiling (Phase 3.6-3.7).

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

### Sender

Edit `main/CMakeLists.txt`:
```cmake
target_compile_options(${COMPONENT_LIB} PRIVATE -DAUTOROE_ROLE_SENDER)
```

```bash
cd firmware/esp32s3_swarmsense
idf.py set-target esp32s3
idf.py build
idf.py -p <PORT> flash
```

### Receiver

Edit `main/CMakeLists.txt`:
```cmake
target_compile_options(${COMPONENT_LIB} PRIVATE -DAUTOROE_ROLE_RECEIVER)
```

```bash
idf.py set-target esp32s3
idf.py build
idf.py -p <PORT> flash
```

## Profiling CSV Output (Phase 3.7)

### Sender CSV Lines
```
CSV_SEND,seq,node_id,label,confidence_q,margin_q,timestamp_ms,payload_len,ok/fail
CSV_SENDER_STATS,total_sent,send_ok,send_fail,bytes_sent,last_seq,uptime_ms
```

### Receiver CSV Lines
```
CSV_RECV,seq,node_id,label,confidence_q,margin_q,tx_timestamp_ms,rx_timestamp_ms,delta_ms,inter_arrival_ms,payload_len,ok/fail,selected_node
CSV_RECEIVER_STATS,total_recv,decode_ok,decode_fail,seq_gap_count,router_count,bytes_recv,last_seq,uptime_ms
```

Note: `delta_ms` = rx_timestamp_ms - tx_timestamp_ms is NOT true one-way latency (clocks unsynchronized). `inter_arrival_ms` is more reliable.

## Profiling Scripts

```powershell
# Two-node profiling workflow
.\scripts\run_two_node_profile.ps1 -SenderPort COM8 -ReceiverPort COM11 -DurationSec 60 -OutDir .\logs

# Parse logs
python scripts\parse_profile_log.py logs\receiver.log --sender-log logs\sender.log --out logs\summary.json
```

## PowerShell Scripts

- `scripts/list_ports.ps1` — enumerate COM ports
- `scripts/flash_sender.ps1 -Port <PORT>` — flash sender
- `scripts/flash_receiver.ps1 -Port <PORT>` — flash receiver
- `scripts/monitor.ps1 -Port <PORT>` — serial monitor
- `scripts/run_two_node_profile.ps1` — two-node profiling workflow
- `scripts/parse_profile_log.py` — parse CSV logs to JSON summary

## Monitor

```bash
idf.py -p <PORT> monitor
```

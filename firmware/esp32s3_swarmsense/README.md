# SwarmSense ESP32-S3 Firmware

ESP-IDF firmware for two-node ESP-NOW metadata exchange, profiling, and RGB status indication.

## Flash roles without editing source

Role is selected via command line. No source file edits required.

```powershell
# List available COM ports
.\scripts\list_ports.ps1

# Flash and monitor a Sender board
.\scripts\flash_node.ps1 -Port COM8 -Role Sender -Monitor

# Flash and monitor a Receiver board
.\scripts\flash_node.ps1 -Port COM11 -Role Receiver -Monitor

# Additional options
.\scripts\flash_node.ps1 -Port COM8 -Role Sender -Clean -Monitor   # clean build + flash + monitor
.\scripts\flash_node.ps1 -Port COM8 -Role Sender -BuildOnly         # build only
.\scripts\flash_node.ps1 -Port COM8 -Role Sender -FlashOnly         # flash only
```

Or open a serial monitor on an already-flashed board:
```powershell
.\scripts\monitor_node.ps1 -Port COM8
.\scripts\monitor_node.ps1 -Port COM11
```

## Status LED semantics (Phase 3.9 simplified palette)

| Event | Color | Pattern | Meaning |
|-------|-------|---------|---------|
| BOOT | White | Solid | System initializing |
| IDLE / PASS | Off | — | No activity / healthy |
| SEND | Blue | 50ms single pulse | Packet transmitted |
| RECV | Green | 50ms single pulse | Packet received |
| ROUTE | White | 50ms single pulse | Router selected specialist |
| WARN | Yellow | 100ms single pulse | Seq gap or degraded |
| ERROR | Red | Triple fast blink → solid | Transport failure |

**Design rules:**
- Pure RGB palette (blue, green, white, yellow, red) — no mixed colours
- 50ms single pulse for high-frequency events (SEND, RECV, ROUTE)
- 100ms single pulse for warning events
- Solid for persistent states (BOOT, ERROR)
- GPIO is board-specific (current verified board uses GPIO 38)

## Build

Role is selected via CMake cache variable. Separate build directories keep artifacts isolated.

```bash
cd firmware/esp32s3_swarmsense

# Sender (set target once)
idf.py -B build_sender -DAUTOROE_NODE_ROLE=SENDER set-target esp32s3
idf.py -B build_sender -DAUTOROE_NODE_ROLE=SENDER build
idf.py -B build_sender -p COM8 flash

# Receiver
idf.py -B build_receiver -DAUTOROE_NODE_ROLE=RECEIVER set-target esp32s3
idf.py -B build_receiver -DAUTOROE_NODE_ROLE=RECEIVER build
idf.py -B build_receiver -p COM11 flash
```

Or use the Python wrapper (avoids MSYS/MINGW conflicts in Git Bash):

```bash
python run_build.py build_sender SENDER
python run_build.py build_receiver RECEIVER
```

## Tests

Run all tests from the repo root:

```bash
pytest tests/ -q
```

Or run specific test groups:

```bash
# LED component structure (15 tests)
pytest tests/test_status_led_component_structure.py -v

# LED Kconfig integration (10 tests)
pytest tests/test_phase3_8_led_config.py -v

# Profiling parser sanity (11 tests)
pytest tests/test_phase3_8_profile_parser_sanity.py -v

# Core CSV parser (15 tests)
pytest tests/test_phase3_7_profile_log_parser.py -v

# Role configuration (6 tests)
pytest tests/test_phase3_8b_role_config.py -v

# Role scripts (9 tests)
pytest tests/test_phase3_8b_role_scripts.py -v

# Simplified LED palette (9 tests)
pytest tests/test_phase3_9_led_simplified_palette.py -v

# Profile parser metrics (5 tests)
pytest tests/test_phase3_9_profile_parser_metrics.py -v

# Profile scripts (5 tests)
pytest tests/test_phase3_9_profile_scripts.py -v
```

**Total:** 85 tests across 9 test files.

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

### swarmsense_model_profiler
- Phase 4.0 stub: profiling handle API, synthetic/invalid data
- Real TFLM + ESP32-S3 board profiling: Phase 4.1

### swarmsense_transport
- Mock transport: `swarmsense_transport.c` (ring buffer, host testing)
- ESP-NOW transport: `swarmsense_transport_espnow.c` (broadcast, mutex queue)

### swarmsense_status_led
- RGB status LED driver (WS2812 via led_strip/RMT)
- API: init, set_role, set_state, on_send, on_recv, on_router_select, on_error, deinit
- Kconfig: ENABLE, GPIO (default 38), BRIGHTNESS (default 64), USE_STRIP

## Profiling CSV Output

### Sender CSV Lines
```
CSV_SEND,seq,node_id,label,confidence_q,margin_q,timestamp_ms,payload_len,ok/fail
CSV_SENDER_STATS,total_sent,send_ok,send_fail,bytes_sent,last_seq,uptime_ms
```

### Receiver CSV Lines
```
CSV_RECV,seq,node_id,label,confidence_q,margin_q,tx_timestamp_ms,rx_timestamp_ms,delta_ms,inter_arrival_ms,payload_len,ok/fail,selected_node
CSV_RECEIVER_STATS,total_recv,decode_ok,decode_fail,seq_gap_count,router_count,router_new_seq,bytes_recv,last_seq,uptime_ms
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

| Script | Purpose |
|--------|---------|
| `scripts/list_ports.ps1` | Enumerate COM ports |
| `scripts/flash_node.ps1` | Unified build+flash for Sender or Receiver |
| `scripts/monitor_node.ps1` | Serial monitor wrapper |
| `scripts/flash_sender.ps1` | Legacy sender flasher (deprecated) |
| `scripts/flash_receiver.ps1` | Legacy receiver flasher (deprecated) |
| `scripts/run_two_node_profile.ps1` | Two-node profiling workflow |
| `scripts/run_multirate_profile.ps1` | Multi-rate ESP-NOW profiling |
| `scripts/run_payload_profile.ps1` | Payload-size ESP-NOW profiling |
| `scripts/parse_profile_log.py` | Parse CSV logs to JSON summary |

## Monitor

```bash
# Direct ESP-IDF monitor
idf.py -p COM8 monitor

# Or using the wrapper script
.\scripts\monitor_node.ps1 -Port COM8
```

## Requirements

- ESP-IDF v6.0.1
- Use `run_build.py` or `flash_node.ps1` to bypass MSYSTEM check in Git Bash
- Python 3.10+ for test suite (pytest, pyserial)

## Phase 4.0: Model Profiler Skeleton (Server-side, 2026-05-01)

Server-side TFLite model export pipeline created:
- DS-CNN, MLP, CNN1D random-weight models exported as .tflite
- C arrays generated for ESP-IDF inclusion
- Model profiler component skeleton: `components/swarmsense_model_profiler/`

Real board profiling (TFLM + ESP32-S3): Phase 4.1.

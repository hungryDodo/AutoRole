# Phase 3.7 Results: Two-Node ESP-NOW Reliability + Latency Profiling

Last updated: 2026-05-01

## Objective

Extend Phase 3.6 smoke test into quantifiable wireless profiling: packet counts, seq continuity, decode success, latency proxy, inter-arrival time, and CSV-style UART logs for analysis.

## Metrics Implemented

### Sender CSV Output
- Per-packet: `CSV_SEND,seq,node_id,label,confidence_q,margin_q,timestamp_ms,payload_len,ok/fail`
- Summary (every 10 packets): `CSV_SENDER_STATS,total_sent,send_ok,send_fail,bytes_sent,last_seq,uptime_ms`

### Receiver CSV Output
- Per-packet: `CSV_RECV,seq,node_id,label,confidence_q,margin_q,tx_timestamp_ms,rx_timestamp_ms,delta_ms,inter_arrival_ms,payload_len,ok/fail,selected_node`
- Summary (every 10 packets): `CSV_RECEIVER_STATS,total_recv,decode_ok,decode_fail,seq_gap_count,router_count,bytes_recv,last_seq,uptime_ms`

### Key Metrics Explained

| Metric | Definition | Reliability |
|--------|-----------|-------------|
| delta_ms | rx_timestamp_ms - tx_timestamp_ms | Rough proxy only — clocks are NOT synchronized across boards |
| inter_arrival_ms | Time between consecutive received packets | Reliable — measured on single board |
| seq_gap_count | Non-consecutive seq_id occurrences | Reliable — detects packet loss |
| packet_loss_estimate | seq_gaps / (seq_gaps + total_recv) | Estimate — may undercount if consecutive packets lost |

## 12-Byte Wire Schema (Unchanged)

| Field | Type | Bytes | Description |
|-------|------|-------|-------------|
| node_id | uint8 | 1 | Sender node ID |
| predicted_label | uint8 | 1 | Argmax class |
| confidence_q | int16 | 2 | Confidence × 1024 |
| margin_q | int16 | 2 | Margin × 1024 |
| seq_id | uint16 | 2 | Sequence number (wraps at 65535) |
| timestamp_ms | uint32 | 4 | Sender uptime via xTaskGetTickCount |

## Build & Flash

```bash
# Sender (Board A)
cd firmware/esp32s3_swarmsense
# Ensure main/CMakeLists.txt has: target_compile_options(${COMPONENT_LIB} PRIVATE -DAUTOROE_ROLE_SENDER)
idf.py set-target esp32s3
idf.py build
idf.py -p COM8 flash

# Receiver (Board B)
# Change CMakeLists.txt to: target_compile_options(${COMPONENT_LIB} PRIVATE -DAUTOROE_ROLE_RECEIVER)
idf.py set-target esp32s3
idf.py build
idf.py -p COM11 flash
```

## Profile Run Commands

### Automated (PowerShell)
```powershell
.\scripts\run_two_node_profile.ps1 -SenderPort COM8 -ReceiverPort COM11 -DurationSec 60 -OutDir .\logs
```

### Manual (Two Terminals)
```powershell
# Terminal 1 — Receiver
idf.py -p COM11 monitor | Tee-Object -FilePath .\logs\receiver.log

# Terminal 2 — Sender
idf.py -p COM8 monitor | Tee-Object -FilePath .\logs\sender.log
```

### Parse Logs
```bash
python firmware/esp32s3_swarmsense/scripts/parse_profile_log.py logs\receiver.log --sender-log logs\sender.log --out logs\summary.json
```

## Test Results

| Test File | Tests | Status |
|-----------|-------|--------|
| test_phase3_7_profile_log_parser.py | 10 | PASS |
| test_phase3_7_espnow_metrics_structure.py | 10 | PASS |

## Real Profile Run (2026-05-01)

Duration: ~65 seconds, 2 ESP32-S3 boards, ESP-NOW broadcast channel 1.

### Summary

| Metric | Value |
|--------|-------|
| Total packets received | 64 |
| Decode success | 100% (64/64) |
| Decode failures | 0 |
| Seq gaps | 1 |
| Packet loss estimate | 1.54% |
| Router decisions | 90 |
| Duration | 64,119 ms |
| Packets/second | 1.0 |
| Inter-arrival mean | 1016.9 ms |
| Inter-arrival std | 123.1 ms |
| Inter-arrival min | 915 ms |
| Inter-arrival max | 1965 ms |
| Last seq (receiver) | 661 |
| Receiver uptime | 90,553 ms |

### Notes
- `delta_ms` values are negative (~-571424 ms) because sender uses `xTaskGetTickCount` (resets on boot) while receiver uses `esp_timer_get_time` (monotonic). These are NOT comparable — expected behavior with unsynchronized clocks.
- Inter-arrival time is the reliable metric: mean 1017ms with 123ms std dev confirms stable 1s send interval.
- 1 seq gap over 64 packets = very low packet loss for indoor 1m distance.
- Receiver uptime (90.5s) > capture duration (64.1s) because boards were already running before capture started.

## Current Limitations

1. **Two-node only** — no third physical board for 3-node specialist routing
2. **No synchronized clock** — delta_ms is a rough proxy, not true one-way latency
3. **No energy measurement** — power profiling not implemented
4. **No real inference** — stub model only, no TFLM/ESP-NN
5. **No real sensor** — synthetic metadata generation
6. **seq wrap handling** — gap detection limited to gap < 1000 to avoid wrap false positives

## Phase 3.8 Recommendations

1. **3-node specialist routing demo** — if third ESP32-S3 board available
2. **TFLM/ESP-NN single-node inference** — real model on hardware
3. **ESP-NOW distance/packet-loss sweep** — vary distance, measure reliability
4. **Energy profiling** — measure current draw during send/receive cycles
5. **Multi-rate profiling** — vary send interval (100ms, 500ms, 1000ms, 5000ms)

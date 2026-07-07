# Lane E Two-Board ESP-NOW Smoke — REAL EVIDENCE

Status: **PASS**

## Real Two-Board ESP-NOW Metadata Transport Achieved

### Hardware
- SENDER: ESP32-S3 COM8, MAC 50:78:7D:14:49:CC, free_heap=266,960
- RECEIVER: ESP32-S3 COM11, MAC 30:ED:A0:AB:A1:84, free_heap=266,944

### Transport
- ESP-NOW broadcast transport initialized on both boards
- Sender transmits label/confidence/margin metadata every ~1053ms
- Receiver successfully receives and decodes ESP-NOW packets
- Router selects correct node for each received packet
- 0 dropped packets, 0 decode failures

### Metrics
- Model profiler invoke: SENDER=21,366us, RECEIVER=21,384us
- Payload: 12 bytes (router_msg encoded)
- Encode time: ~13us
- Send call time: ~510us
- Inter-arrival: ~1053ms (matches SEND_INTERVAL_MS=1000)

### Evidence Tokens
- RECV #1..#44 with full metadata (node, label, conf, margin, seq, len)
- ROUTER selected_node for every received packet
- PASS: "ESP-NOW metadata smoke test succeeded"
- CSV_RECV lines with delta_ms, inter_arrival_ms, selected_node
- CSV_SENDER_STATS and CSV_RECEIVER_STATS summaries

### Fix Applied
- sensor_input.c: UART code guarded with `#ifdef CONFIG_AUTOROE_INPUT_BACKEND_UART`
- sdkconfig: reverted to SYNTHETIC backend (no uart_rx task)
- Root cause was UART backend accidentally enabled during compilation fix

This is the first real two-board ESP-NOW metadata transport evidence in the Phase 4 series.

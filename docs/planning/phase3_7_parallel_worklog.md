# Phase 3.7 Parallel Worklog

Last updated: 2026-05-01

## Subagent Dispatch

| Agent | Task | Status |
|-------|------|--------|
| firmware-agent | CSV metrics logging in app_main.c | RUNNING |
| parser-agent | parse_profile_log.py + test fixtures | RUNNING |
| windows-agent | run_two_node_profile.ps1 | RUNNING |
| test-agent | test_phase3_7_*.py | RUNNING |

## Task Breakdown

### Task A: Extend metadata message or stats
- 12-byte wire schema: node_id(1) + label(1) + confidence_q(2) + margin_q(2) + seq_id(2) + timestamp_ms(4)
- timestamp_ms already exists, filled with xTaskGetTickCount() * portTICK_PERIOD_MS
- Decision: DO NOT change wire schema. Add local rx_timestamp_ms on receiver side only.
- Add esp_timer_get_time()/1000 for accurate local timing.

### Task B: Sender metrics
- Per-packet CSV: CSV_SEND,seq,node_id,label,confidence_q,margin_q,timestamp_ms,payload_len,ok/fail
- Periodic summary: CSV_SENDER_STATS,total_sent,send_ok,send_fail,bytes_sent,last_seq,uptime_ms
- Print every 10 packets for summary, every packet for CSV

### Task C: Receiver metrics
- Per-packet CSV: CSV_RECV,seq,node_id,label,confidence_q,margin_q,tx_timestamp_ms,rx_timestamp_ms,delta_ms,inter_arrival_ms,payload_len,ok/fail,selected_node
- Periodic summary: CSV_RECEIVER_STATS,total_recv,decode_ok,decode_fail,seq_gap_count,router_count,bytes_recv,last_seq,uptime_ms
- delta_ms = rx - tx (NOT true one-way latency, clocks unsynchronized)
- inter_arrival_ms = time since last packet (more reliable)
- seq_gap_count = non-consecutive seq_id count (wrap-safe)

### Task D: PowerShell timed monitor
- run_two_node_profile.ps1 with -SenderPort, -ReceiverPort, -DurationSec, -OutDir
- Generate manual commands for dual-terminal workflow

### Task E: Log parser helper
- parse_profile_log.py (stdlib only)
- Parse CSV_RECV/CSV_SENDER_STATS/CSV_RECEIVER_STATS lines
- Output JSON summary with packet loss, inter-arrival stats, delta_ms stats

### Task F: Tests
- test_phase3_7_profile_log_parser.py (parser tests with fixture)
- test_phase3_7_espnow_metrics_structure.py (firmware source structure tests)

### Task G: Real profile run
- 60s run with COM8 sender, COM11 receiver
- Save logs to firmware/esp32s3_swarmsense/logs/ (gitignored)
- Parse and generate summary

### Task H: Documentation
- phase3_7_results.md
- Update current_task.md, progress.md, findings.md, README.md

### Task I: Checkpoint
- git commit (no build artifacts, no long logs)

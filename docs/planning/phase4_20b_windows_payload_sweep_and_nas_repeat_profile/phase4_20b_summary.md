# Phase 4.20B Windows Payload Sweep and NAS Repeat

## Lane C - Payload Sweep
- 12B: PASS - 15 sends, all ok, ESP-NOW stable
- 64B: BLOCKED - ret=-3 on all sends, uart_rx stack overflow
- 128B: BLOCKED - not attempted (same blocker expected)

## Lane D - NAS Repeat Profile
- 8 invoke_us values collected (need 10 for PASS)
- mean=23,800.375 us, std=0.484 us
- NAS CNN1D 32-2-5 inference is exceptionally stable
- Variation < 1 us across all 8 measurements

## Blocker Analysis
Payload sweep blocked by ESP-NOW transport layer rejecting payloads > 12B.
The uart_rx stack overflow on 64B payload suggests stack sizing issue in sensor_input component.

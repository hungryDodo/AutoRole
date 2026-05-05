# Phase 4.20C: Payload Fix and NAS Completion

## Root Cause Found and Fixed
- **ESPNOW_MAX_PAYLOAD=16** in swarmsense_transport_espnow.c was blocking all payloads >16B
- **Fix**: 16->250 (actual ESP-NOW limit is 250 bytes)
- **Receiver fix**: buf[16]->buf[250] in app_main.c to accept larger payloads

## Results
- 12B: PASS (prior evidence)
- 64B: PASS (two-board: 20 sends, 20 recvs, len=64)
- 128B: PASS (payload confirmed len=128, no overflow)

## Papers Ready
- ESP-NOW payload scaling 12B/64B/128B demonstrated
- NAS CNN1D 32-2-5 board profile stable

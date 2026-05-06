# Manual PPK2 Instructions

## Protocol
- Warmup: 10s (ignore first 10s of recording)
- Record: 60s
- Repeats: 3 per mode
- Voltage: 3.3V

## Per-row procedure
1. Flash corresponding mode firmware to COM8.
2. For CW_GOSSIP_PERIODIC: also flash COM11 with same binary.
3. Connect PPK2 to board power rail.
4. Start PPK2 recording.
5. Ignore first 10s as warmup.
6. Record 60s.
7. Export CSV to ppk2_exports/phase4_23b_windows_ppk2_power_sanity/.
8. Take screenshot of PPK2 UI.
9. Fill ppk2_measurement_index.csv with exported CSV paths and screenshot paths.

## Modes
1. IDLE_LED_OFF — LED off, idle loop
2. IDLE_LED_WHITE — LED white, idle loop
3. MODEL_LOOP — continuous TFLM inference
4. ESPNOW_TX_PERIODIC — ESP-NOW broadcast, payload=64, interval=500ms
5. CW_GOSSIP_PERIODIC — CW-Gossip consensus, interval=500ms

## Do not claim energy savings until CSVs are analyzed.

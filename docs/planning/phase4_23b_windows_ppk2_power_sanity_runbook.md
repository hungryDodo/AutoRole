# Phase 4.23B Windows PPK2 Power Sanity Runbook

Manual PPK2 protocol:
- warmup: 5-10s
- record: 60s
- repeats: 3
- export CSV and screenshot
- LED off for formal modes

Initial modes:
1. IDLE_LED_OFF
2. IDLE_LED_WHITE
3. MODEL_LOOP
4. ESPNOW_TX_PERIODIC payload=64 interval=500ms
5. CW_GOSSIP_PERIODIC interval=500ms

Metrics:
- mean current mA
- peak current mA
- average power mW
- energy per event mJ
- delta energy vs idle
- energy per bit for radio modes

Do not claim energy savings until CSVs are analyzed.
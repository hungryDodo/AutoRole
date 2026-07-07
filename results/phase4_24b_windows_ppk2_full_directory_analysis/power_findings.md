# PPK2 Power Findings

Generated from 13 measurement folders.

## Dataset Inventory

- Measurement folders: 13
- Total runs discovered: 39
- Runs parsed successfully: 39
- Parse failures: 0

## Active-Mode Baseline Table

| Mode | Role | Mean (mA) | Median (mA) | P95 (mA) | Max (mA) | Mean Power (mW) |
|------|------|-----------|-------------|----------|----------|-----------------|
| IDLE_LED_OFF | none | 50.47 | 49.77 | 54.21 | 74.99 | 166.55 |
| IDLE_LED_WHITE | none | 52.42 | 52.23 | 57.17 | 78.46 | 172.97 |
| MODEL_LOOP | none | 64.75 | 64.83 | 69.04 | 90.64 | 213.66 |
| ESPNOW_TX_PERIODIC | sender | 112.64 | 112.09 | 116.59 | 517.54 | 371.72 |
| ESPNOW_RX_IDLE | receiver | 111.79 | 111.09 | 117.09 | 149.00 | 368.92 |
| CW_GOSSIP_TX | sender | 112.87 | 112.09 | 118.59 | 522.16 | 372.48 |
| CW_GOSSIP_RX | receiver | 110.97 | 110.59 | 117.59 | 149.00 | 366.20 |
| ESPNOW_TX_PERIODIC | sender | 110.80 | 110.09 | 113.84 | 503.16 | 365.63 |
| ESPNOW_RX_IDLE | receiver | 109.98 | 109.59 | 113.84 | 147.48 | 362.95 |
| ESPNOW_TX_PERIODIC | sender | 112.48 | 112.09 | 117.09 | 516.18 | 371.18 |
| ESPNOW_RX_IDLE | receiver | 110.84 | 110.59 | 115.09 | 149.50 | 365.78 |
| ESPNOW_TX_PERIODIC | sender | 113.56 | 112.84 | 117.34 | 514.82 | 374.74 |
| ESPNOW_RX_IDLE | receiver | 111.43 | 110.84 | 116.34 | 150.00 | 367.73 |

## Payload/Interval Sweep Table

| Comparison | Base Mean (mA) | Target Mean (mA) | Delta (mA) | % Change |
|------------|----------------|------------------|------------|----------|
| TX 128B@1000ms vs baseline | 112.64 | 110.80 | -1.84 | -1.6% |
| TX 64B@1000ms vs baseline | 112.64 | 112.48 | -0.16 | -0.1% |
| TX 16B@500ms vs baseline | 112.64 | 113.56 | 0.92 | 0.8% |
| RX 128B@1000ms vs baseline | 111.79 | 109.98 | -1.81 | -1.6% |
| RX 64B@1000ms vs baseline | 111.79 | 110.84 | -0.95 | -0.9% |
| RX 16B@500ms vs baseline | 111.79 | 111.43 | -0.36 | -0.3% |

## Key Findings

- **LED delta**: 1.95 mA (3.9%) IDLE_LED_WHITE vs IDLE_LED_OFF
- **Model loop delta**: 14.28 mA (28.3%) MODEL_LOOP vs IDLE_LED_OFF
- **ESP-NOW TX** baseline: mean=112.64 mA, max=517.54 mA
- **ESP-NOW TX** 128B@1000ms: mean=110.80 mA, max=503.16 mA
- **ESP-NOW TX** 64B@1000ms: mean=112.48 mA, max=516.18 mA
- **ESP-NOW TX** 16B@500ms: mean=113.56 mA, max=514.82 mA
- **ESP-NOW RX** baseline: mean=111.79 mA, max=149.00 mA
- **ESP-NOW RX** 128B: mean=109.98 mA, max=147.48 mA
- **ESP-NOW RX** 64B: mean=110.84 mA, max=149.50 mA
- **ESP-NOW RX** 16B: mean=111.43 mA, max=150.00 mA
- **CW-Gossip TX overhead**: 0.23 mA (0.2%) vs raw ESP-NOW TX
- **CW-Gossip RX overhead**: -0.82 mA (-0.7%) vs raw ESP-NOW RX

- **Payload scaling observations**:
  - TX 128B@1000ms vs baseline: delta=-1.84 mA, -1.6%
  - TX 64B@1000ms vs baseline: delta=-0.16 mA, -0.1%
  - RX 128B@1000ms vs baseline: delta=-1.81 mA, -1.6%
  - RX 64B@1000ms vs baseline: delta=-0.95 mA, -0.9%
- **Interval scaling observations**:
  - TX 16B@500ms vs baseline: delta=0.92 mA, 0.8%
  - RX 16B@500ms vs baseline: delta=-0.36 mA, -0.3%
- **TX peak current observation**: max observed = 517.54 mA

## Claim Boundary

- No sleep-mode claim.
- No BLE/UDP/TCP claim.
- No energy-saving claim.
- Current evidence is 2-node ESP32-S3 active-mode PPK2 evidence.

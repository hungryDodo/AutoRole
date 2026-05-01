# Phase 4.0b Energy Estimate: First-Order Analysis

Date: 2026-05-01

## Important Disclaimer

**This is NOT measured energy data.** This is an order-of-magnitude estimate based on
ESP32-S3 datasheet values and published benchmarks. All numbers have significant
uncertainty (±50% or more). Cannot be used as a citation in the paper.

## Reference Data from Phase 3.7/3.9

| Metric | Value | Source |
|--------|-------|--------|
| Metadata payload | 12 bytes | Phase 3.7 wire schema |
| Send interval | ~1000ms (varied) | Phase 3.9b |
| Inter-arrival mean | 1541ms | Phase 3.9b (1000ms interval) |
| TX timestamp | via xTaskGetTickCount | Phase 3.7 |
| No clock sync between boards | — | Phase 3.9b limitation |

## ESP32-S3 Power Numbers (from Espressif Datasheet)

| Mode | Current (typical) | Voltage | Note |
|------|-------------------|---------|------|
| Wi-Fi TX (ESP-NOW) | ~200-300 mA | 3.3V | PA at max power |
| Wi-Fi RX | ~100 mA | 3.3V | |
| Modem-sleep (Wi-Fi OFF) | ~20-30 µA | 3.3V | CPU paused |
| Light-sleep | ~800 µA | 3.3V | CPU suspended |
| Deep-sleep | ~8 µA | 3.3V | RTC running |
| CPU active (240 MHz) | ~40-80 mA | 3.3V | depending on load |

**Critical observation**: Wi-Fi TX current (~250 mA) is 3-4 orders of magnitude higher than
modem-sleep (~20 µA). Therefore, reducing TX duration is the primary energy lever.

## First-Order Energy Model

### Per-Event Energy Breakdown

For ONE metadata transmission event (at 1000ms interval):

```
E_total = E_idle + E_sample + E_infer + E_encode + E_tx + E_rx

Where:
E_idle     = I_sleep × V × t_idle
E_sample   = I_active × V × t_sample  (negligible, ~µJ)
E_infer    = I_cpu × V × t_infer      (mJ range for MLP)
E_encode   = I_cpu × V × t_encode     (~µJ, negligible)
E_tx       = I_tx × V × t_tx          (primary energy cost)
E_rx       = I_rx × V × t_rx          (negligible for broadcast)
```

### TX Energy Calculation

ESP-NOW TX time for 12-byte payload at ~1 Mbps:
- Bits: 12 bytes × 8 = 96 bits
- Plus overhead: preambles, headers, ACK → ~500 µs total TX time

```
E_tx_12B = I_tx × V × t_tx
         = 250 mA × 3.3V × 0.0005 s
         = 0.25 × 3.3 × 0.0005 J
         = 0.4125 mJ
```

Raw sensor upload (200 bytes, e.g., 27 channels × 5 samples = 135 bytes, padded to ~200):
```
E_tx_200B = 250 mA × 3.3V × (200×8/1e6) s
           = 0.825 mJ  (2× the 12B case)
```

**Important**: This ignores connection setup overhead, contention, and retransmission.

### Inference Energy

MLP model (74,312 params, float32):
- TFLM inference on ESP32-S3 (~240 MHz): ~1-5 ms
- Energy: I_cpu(60mA) × V(3.3V) × t(0.003s) ≈ 0.6 mJ

CNN1D model (3,880 params):
- TFLM inference: ~0.3-1 ms
- Energy: I_cpu(60mA) × V(3.3V) × t(0.001s) ≈ 0.2 mJ

DS-CNN minimal (28 params, ~0.03 mJ):

**Note**: The DS-CNN from Phase 4.0 has only 28 params and is too small for realistic
inference energy. A proper DS-CNN v2 (see Phase 4.1) would be ~10-15K params.

### Idle Energy

Between sends (1000ms interval):
- Modem-sleep: I_sleep = 20 µA
- E_idle = 20 µA × 3.3V × 0.9995 s ≈ 0.066 mJ

Per-second idle energy is dominated by sleep current — negligible compared to TX bursts.

## Comparison: Raw Upload vs Local Inference + Metadata

| Mode | TX Energy | Compute Energy | Total per event |
|------|-----------|---------------|-----------------|
| Raw upload (200B) | 0.825 mJ | 0 (server-side) | ~0.825 mJ |
| Local inference + metadata (12B) | 0.412 mJ | 0.2-0.6 mJ | ~0.6-1.0 mJ |

**Break-even analysis**:
- Local method wins if: E_infer < E_tx_raw - E_tx_metadata
- 0.6 mJ (infer) < 0.825 - 0.412 = 0.413 mJ → **FALSE** for MLP
- For smaller model (CNN1D, 0.2 mJ): 0.2 < 0.413 → **POSSIBLE**

**This is the critical finding**: For the MLP model, inference energy alone (~0.6 mJ)
may exceed the TX energy savings from using metadata instead of raw upload.
The DS-CNN/CNN1D is more likely to show an energy advantage.

**This is an ESTIMATE with significant uncertainty — real measurements may differ.**

## Order-of-Magnitude Summary

| Component | Energy (mJ) | Uncertainty |
|-----------|-------------|-------------|
| TX 12B metadata | 0.4 | ±30% |
| TX 200B raw | 0.8 | ±30% |
| MLP inference | 0.3-0.6 | ±50% |
| CNN1D inference | 0.1-0.3 | ±50% |
| DS-CNN v2 inference | 0.05-0.15 | ±50% |
| Idle (1s sleep) | 0.07 | ±20% |

## Key Uncertainties

1. **TX current**: ESP-NOW TX current varies with PA power setting, antenna, voltage
2. **TX duration**: Depends on bitrate, ACK waiting time, contention
3. **Inference time**: TFLM performance on ESP32-S3 varies with model architecture,
   arena size, and whether model is in flash or RAM
4. **Sleep current**: Varies with Wi-Fi power save mode, RTC state
5. **No clock sync**: Cannot directly measure per-packet TX energy from Phase 3.7 logs

## What This Analysis Tells Us

1. **TX duration is the primary lever** — reducing bytes from 200 to 12 saves ~0.4 mJ per TX
2. **Inference energy must be LOW to realize the benefit** — if E_infer > 0.4 mJ, the benefit disappears
3. **MLP inference is borderline** — 0.6 mJ inference vs 0.4 mJ TX savings → no margin
4. **CNN1D/DS-CNN is more favorable** — 0.2 mJ inference vs 0.4 mJ savings → positive margin
5. **Active time fraction matters** — if sending more frequently than 1s, idle energy becomes significant

## Real Measurements Required

This estimate shows the energy claim is **plausible but not guaranteed**.
To validate:
- Measure actual TX current and duration for 12B vs 200B
- Measure actual inference energy on ESP32-S3 for each model
- Measure idle/sleep current in steady-state operation

**If CNN1D inference < 0.3 mJ AND TX savings > 0.3 mJ → local method is energy-positive.
If MLP inference > 0.5 mJ → energy advantage is marginal or negative.**

## References

- ESP32-S3 datasheet (Espressif): typical Wi-Fi TX current 200-300 mA @ 3.3V
- EEMBC Helium benchmarks: inference energy for small models on embedded MCUs
- MLPerf Tiny inference benchmarks for Cortex-M class devices
# Power Measurement Plan (Phase 4.0b)

Date: 2026-05-01

## Recommended Equipment

1. **Joulescope JS220** (~$500) — Best for dynamic waveforms, auto-ranging
2. **Otii Arc** (~$600) — Excellent for sleep current, good for ESP32
3. **Nordic PPK2** (~$100) — Budget option, good for current peaks
4. **INA226 + shunt** (~$20) — DIY option, requires oscilloscope
5. **Oscilloscope + current shunt** — Minimal setup

Recommendation: Joulescope JS220 for research (best UI, auto-ranging handles sleep+active transitions).

## Measurement Setup

### Option A: USB 5V Whole-Board (Simplest)
- Cut USB VBUS wire, insert 0.1Ω shunt
- Measure voltage drop across shunt
- Pros: No board modification, easy
- Cons: Includes USB-UART chip, LDO, LED overhead (~10-30mA idle)

### Option B: 3.3V Rail (Most Accurate)
- Remove LDO, power directly from bench supply at 3.3V
- Insert shunt on 3.3V rail
- Pros: Measures only ESP32-S3 module
- Cons: Requires hardware modification, risk of damage

Recommendation: Start with Option A (USB), move to Option B if overhead is too high.

## Experimental Modes

| Mode | Payload | Description |
|------|---------|-------------|
| Idle | 0 bytes | No activity, Wi-Fi idle/sleep |
| Metadata TX | 12 bytes | Normal operation (Phase 3.7) |
| Raw TX (simulated) | ~200 bytes | Raw sensor data upload |
| Local inference | N/A | Measure inference-only energy |

## Key Metrics

- Average current (mA) over 10-second window
- Peak current (mA) during TX burst
- Energy per window (mJ) = average_current × voltage × duration
- Energy per decision (mJ) = energy per TX event / TX events
- Battery lifetime estimate (hours/days) from average draw

## GPIO Marker Alignment

With swarmsense_profiler enabled:
1. Record GPIO 39/40/41 simultaneously with current measurement
2. Edge detection: rising = phase begin, falling = phase end
3. Compute energy per phase: I_avg × V × duration
4. Attribute energy to INFER / TX / ROUTE / ENCODE

## What to Publish vs Debug

Can publish in paper:
- Average TX current for 12B metadata
- Energy per inference (with model name and input shape)
- Comparative estimate: metadata vs raw upload (order-of-magnitude)

Cannot publish (debug only):
- Per-packet energy without proper calibration
- Battery lifetime without real battery capacity test
- Absolute energy values without equipment calibration

## Next Steps After Measurement

1. If local inference + metadata < raw upload: "Energy advantage confirmed"
2. If not significant: Pivot to bandwidth/privacy/latency framing
3. If local > raw: Re-examine architecture (unlikely given 12B vs 200B)
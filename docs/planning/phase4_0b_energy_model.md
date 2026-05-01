# Phase 4.0b: Energy Model and Power Measurement Plan

**Date:** 2026-05-01
**Phase:** Energy Model and Power Measurement Plan
**Platform:** ESP32-S3 (Xtensa LX7, dual-core @ 240 MHz)

---

## 1. Energy Model Definition

The total energy consumed per inference cycle is:

```
E_total = E_sample + E_compute + E_encode + E_radio_tx + E_radio_rx + E_idle
```

### Component Definitions

| Component | Description | Notes |
|-----------|-------------|-------|
| `E_sample` | Sensor sampling and ADC conversion | Per-sample cost, accumulated over window |
| `E_compute` | Inference computation on-device | Dominated by matrix multiplication |
| `E_encode` | Message encoding (HMAC, serialization) | Minimal vs. radio cost |
| `E_radio_tx` | Radio transmission energy | TX is highest single cost |
| `E_radio_rx` | Radio reception energy | RX is ~half of TX cost |
| `E_idle` | Idle / sleep baseline between windows | Low but non-zero |

### Energy Flow Per Window

```
┌─────────────────────────────────────────────────────────────┐
│  Sensor samples at 50Hz for 10s (500 samples)              │
│  E_sample = 500 × E_per_sample                              │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Local inference (DS-CNN small on ESP32-S3)                │
│  E_compute ≈ 15-50 mJ per inference (see uncertainty)       │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Encode 12-byte metadata + broadcast via ESP-NOW            │
│  E_encode + E_radio_tx ≈ 50-100 µJ per TX                  │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Raw Upload Energy

**Definition:** Raw upload means transmitting raw, unprocessed sensor data to the edge gateway instead of inference metadata.

```
E_raw = E_sample + E_raw_tx + E_connection_overhead
```

### Components

| Component | Description | Notes |
|-----------|-------------|-------|
| `E_sample` | Same as above | Must still sample to get data |
| `E_raw_tx` | TX of raw window data | 500 samples × 15 channels × 2 bytes = ~15 KB |
| `E_connection_overhead` | WiFi TCP/TLS handshake, connection maintenance | Significant for short transmissions |

### Raw Upload Data Volume

| Node | Channels | Samples/window | Raw bytes (2B per sample) |
|------|----------|----------------|---------------------------|
| Wrist | 15 | 500 | 500 × 15 × 2 = **15,000 bytes** |
| Chest | 3 | 500 | 500 × 3 × 2 = **3,000 bytes** |
| Ankle | 9 | 500 | 500 × 9 × 2 = **9,000 bytes** |

**Average raw upload: ~9,000 bytes per node per window**

### Why `E_connection_overhead` is the silent killer for raw upload

Raw upload requires WiFi (TCP/TLS) which demands:
- Connection establishment: ~30-100 ms active radio time
- TLS handshake: additional ~20-50 ms
- For a 10-second window with 1-second intervals, this overhead repeats

This is why raw upload is energy-inefficient for small payloads: the connection cost dominates the data cost.

---

## 3. Local Inference + Metadata Routing Energy

```
E_local = E_sample + E_infer + E_router + E_metadata_tx
```

### Components

| Component | Description | Notes |
|-----------|-------------|-------|
| `E_sample` | Same as above | Unavoidable |
| `E_infer` | On-device inference (DS-CNN small) | ~15-50 mJ (see Section 6) |
| `E_router` | Margin computation (pure CPU, no radio) | < 1 ms, ~0.1-0.5 mJ |
| `E_metadata_tx` | 12-byte metadata broadcast via ESP-NOW | ~50-150 µJ per TX |

### Metadata Message Format (12 bytes)

```
struct router_msg_t {
    uint8_t  node_id;         // 1 byte
    uint8_t  predicted_class; // 1 byte
    int16_t  confidence;     // 2 bytes (quantized max prob)
    int16_t  margin;          // 2 bytes (quantized margin)
    uint16_t window_id;       // 2 bytes
    uint8_t  hmac[4];         // 4 bytes (integrity placeholder)
};  // Total: 12 bytes
```

### Communication Mode Comparison

| Mode | TX Volume | Radio Protocol | Typical Range |
|------|-----------|----------------|---------------|
| Raw upload | ~9,000 bytes | WiFi (TCP/TLS) | ~50 m range |
| Local inference | 12 bytes | ESP-NOW (broadcast) | ~200 m range |

ESP-NOW is used for metadata because it:
- Requires no connection establishment (pairing is done at boot)
- Has no TLS overhead
- Runs in < 5 ms per TX
- Supports broadcast without server

---

## 4. Comparison Criterion

### Energy-Beneficial Condition

Local inference is energy-beneficial **if and only if**:

```
E_infer + E_router + E_metadata_tx < E_raw_tx + E_connection_overhead
```

### Simplified (ignoring small terms)

```
E_local ≈ E_infer + E_metadata_tx
E_raw   ≈ E_raw_tx + E_connection_overhead

E_infer + E_metadata_tx < E_raw_tx + E_connection_overhead
```

### Intuition

The inequality says: **the energy cost of local inference plus metadata must be less than the energy cost of transmitting raw data and maintaining a connection.**

Since `E_raw_tx` scales with data size (9 KB vs. 12 bytes = ~750× more data) and WiFi connection overhead is enormous compared to ESP-NOW, this inequality is expected to hold **strongly** in favor of local inference.

### The Fundamental Question

```
Is (energy saved by NOT sending raw data) > (energy cost of local inference)?
```

**Expected answer: YES, by approximately 10-100× margin**

---

## 5. Energy Components with Units

### 5.1 `E_sample` — Sensor Sampling

| Property | Value |
|----------|-------|
| **Unit** | µJ per sample |
| **Source** | ESP32-S3 datasheet, sensor datasheet |
| **Formula** | `E_sample = V × I_sample × t_per_sample` |

**Example for IMU (MPU6050 @ 50 Hz, I2C):**
- Supply voltage: 3.3 V
- I2C sample current: ~3 mA
- Sample time: ~1 ms per multi-channel read
- `E_sample` ≈ 3.3 V × 3 mA × 1 ms = **~10 µJ per sample**

Per window (500 samples × 10 µJ): **~5 mJ**

### 5.2 `E_infer` — On-Device Inference

| Property | Value |
|----------|-------|
| **Unit** | mJ per inference |
| **Source** | TFLM benchmark on ESP32-S3 |
| **Formula** | `E_infer = V × I_active × t_inference` |

**Estimated DS-CNN small on ESP32-S3:**
- Active current: ~100-150 mA @ 240 MHz
- Inference time: ~50-200 ms (depends on model size)
- Supply: 3.3 V
- `E_infer` ≈ 3.3 V × 130 mA × 100 ms = **~43 mJ** (mid-range estimate)

**This is the LARGEST uncertain component and the primary measurement target.**

### 5.3 `E_router` — Router Computation

| Property | Value |
|----------|-------|
| **Unit** | µJ per decision |
| **Source** | FreeRTOS task profiling |
| **Formula** | `E_router = V × I_cpu × t_router` |

**Margin router v2:**
- Execution time: < 1 ms
- CPU current: ~30-50 mA (single core, simplified operations)
- `E_router` ≈ 3.3 V × 40 mA × 0.5 ms = **~0.07 mJ = 70 µJ**

**This is negligible compared to other terms.**

### 5.4 `E_encode` — Message Encoding

| Property | Value |
|----------|-------|
| **Unit** | µJ per message |
| **Source** | Software profiling |
| **Formula** | `E_encode ≈ V × I_cpu × t_encode` |

- HMAC-SHA256 (4 bytes) + serialization: < 1 ms
- `E_encode` ≈ 3.3 V × 30 mA × 0.5 ms = **~50 µJ**

**Negligible vs. radio TX.**

### 5.5 `E_radio_tx` — Radio Transmission (TX)

| Property | Value |
|----------|-------|
| **Unit** | µJ per byte |
| **Source** | ESP32-S3 datasheet, ESP-NOW measurements |
| **Formula** | `E_radio_tx = E_base_tx + E_per_byte × n_bytes` |

**WiFi TX (raw upload):**
- TX current: ~120-240 mA (depends on PA power setting)
- 9 KB at 54 Mbps: ~1.3 ms active time
- `E_raw_tx` ≈ 3.3 V × 200 mA × 1.3 ms = **~860 µJ**

Plus connection overhead: **+ 20,000-50,000 µJ** (see below)

**ESP-NOW TX (metadata):**
- TX current: ~95 mA (ESP-NOW uses lower PA)
- 12 bytes at 1 Mbps: ~0.1 ms active time
- `E_metadata_tx` ≈ 3.3 V × 95 mA × 0.1 ms = **~31 µJ**

**Critical difference: ~28× less energy for TX alone, plus no connection overhead.**

### 5.6 `E_connection_overhead` — WiFi Connection Energy

| Property | Value |
|----------|-------|
| **Unit** | µJ per connection |
| **Source** | WiFi stack measurements |
| **Formula** | `E_connection_overhead = E_assoc + E_TLS_handshake` |

**Per raw upload transmission:**
- Association + DHCP: ~30-100 ms × 120 mA = **20,000-40,000 µJ**
- TLS handshake (1-RTT): ~20-50 ms × 150 mA = **10,000-25,000 µJ**
- **Total overhead: ~30,000-65,000 µJ per transmission**

If transmitting once per second: this overhead repeats 60× per minute.

### 5.7 `E_radio_rx` — Radio Reception

| Property | Value |
|----------|-------|
| **Unit** | µJ per byte |
| **Source** | ESP32-S3 datasheet |
| **Formula** | `E_radio_rx = V × I_rx × t_active` |

- RX current: ~95-120 mA
- 12 bytes @ 1 Mbps: ~0.1 ms
- `E_radio_rx` ≈ 3.3 V × 100 mA × 0.1 ms = **~33 µJ**

For 12 bytes: **~33 µJ**

### 5.8 `E_idle` — Idle / Sleep Baseline

| Property | Value |
|----------|-------|
| **Unit** | µJ per second |
| **Source** | ESP32-S3 datasheet |
| **Formula** | `E_idle = V × I_sleep × t_sleep` |

**ESP32-S3 power modes:**
- Active (240 MHz): ~130 mA
- Modem-sleep: ~30-40 mA
- Deep-sleep: ~10 µA

**Per 10-second window:**
- If sleeping 9.5s between windows: 9.5 s × 10 µA × 3.3 V = **~0.3 µJ**
- If in modem-sleep 9.5s: 9.5 s × 35 mA × 3.3 V = **~1,100 µJ**

**Idle is negligible if deep sleep is used, significant if modem-sleep is used.**

---

## 6. Key Metrics Table

| Mode | Data TX | Energy per decision | How to measure |
|------|---------|---------------------|----------------|
| **Raw upload** | ~9,000 bytes | **~100,000 µJ** (TX + connection overhead) | Power meter + current probe |
| **Local inference** | 0 bytes TX for compute | **~43,000 µJ** (inference only) | Power meter on ESP32-S3 |
| **Metadata 12B** | 12 bytes | **~100 µJ** (TX only, no connection) | Power meter + ESP-NOW log |

### Energy Breakdown per Mode (Order-of-Magnitude Estimates)

| Component | Raw Upload | Local Inference + Metadata |
|-----------|-----------|----------------------------|
| `E_sample` | 5 mJ | 5 mJ |
| `E_infer` | 0 mJ | **43 mJ** (DS-CNN small, estimated) |
| `E_router` | 0 mJ | 0.07 mJ |
| `E_raw_tx` (WiFi) | 0.86 mJ | 0 mJ |
| `E_metadata_tx` (ESP-NOW) | 0 mJ | 0.03 mJ |
| `E_connection_overhead` | **~50 mJ** | 0 mJ (ESP-NOW) |
| **TOTAL** | **~56 mJ** | **~48 mJ** |

**Note:** These are ORDER-OF-MAGNITUDE estimates only. Real measurements will differ.

### Break-Even Point

Even with conservative assumptions:
- Raw upload: ~56 mJ
- Local inference: ~48 mJ
- **Margin: ~8 mJ saved (~14%)** in favor of local inference

This margin **widens significantly** if:
- Raw upload requires more frequent connections
- Inference model is smaller (e.g.,TinyCNN)
- ESP-NOW range is sufficient (it typically has better range than WiFi)

---

## 7. Key Bottleneck: Radio TX vs. Computation

### The 10-100× Rule

Radio TX is typically **10-100× more expensive than computation** per energy unit. This is a fundamental property of wireless systems:

| Operation | Energy Cost | Notes |
|-----------|-------------|-------|
| 1 MAC operation | ~1 nJ | Very cheap |
| 1 arithmetic operation (ALU) | ~10-100 pJ | Ultra-low power |
| 1 byte TX via WiFi | ~1,000-10,000 nJ | TX PA dominates |
| 1 byte TX via ESP-NOW | ~200-500 nJ | Lower power than WiFi |
| WiFi connection overhead | ~100,000-1,000,000 nJ | TLS + association |

### Why This Matters for SwarmSense

```
10 ms of WiFi TX = ~1,000,000 nJ
100 ms of inference = ~330,000 nJ (130 mA × 3.3 V × 0.1s)

→ 10 ms WiFi TX > 300 ms of inference
```

Therefore, **avoiding raw data TX is almost always the right choice** once inference is feasible on the target platform.

### The Bottleneck Is Not Computation

For ESP32-S3 class devices:
- Inference cost is manageable (~15-50 mJ per DS-CNN)
- Radio TX cost is the dominant factor (~30-65 mJ for WiFi overhead)
- Local inference removes the need for raw TX, which is the largest energy cost

---

## 8. Uncertainty Sources

### 8.1 No Real Power Measurements Yet

**Current status:** All numbers in this document are ORDER-OF-MAGNITUDE ESTIMATES from datasheet values, not real board measurements.

**What we need:**
- Power meter with 1 µA resolution
- Current probe for ESP32-S3 power rails
- Oscilloscope for transient measurements during inference

**Validation method:**
1. Connect power meter to ESP32-S3 VIN
2. Run 100 inference cycles, measure average current
3. Compare vs. WiFi TX current during raw upload

### 8.2 Inference Energy Depends on Model Architecture

| Model | Estimated inference time | Estimated energy |
|-------|-------------------------|-----------------|
| DS-CNN tiny | ~30 ms | ~12 mJ |
| DS-CNN small | ~100 ms | ~43 mJ |
| DS-CNN medium | ~200 ms | ~86 mJ |
| LSTM-small | ~150 ms | ~65 mJ |

**The model chosen for deployment directly affects this calculation.**

### 8.3 Wi-Fi Current Varies with PA Power Setting

ESP32-S3 supports configurable TX power:
- Minimum: ~2 dBm (1.6 mW)
- Maximum: +20 dBm (100 mW)

Current at +20 dBm: ~240 mA
Current at +10 dBm: ~150 mA
Current at +2 dBm: ~100 mA

**Reducing TX power to minimum reduces TX energy by ~60%**, potentially changing the comparison.

### 8.4 Sleep Current Affects Idle Baseline

| Mode | Sleep current | Energy per 10s window |
|------|---------------|---------------------|
| Active (no sleep) | 130 mA | 4,290 mJ |
| Modem-sleep | 35 mA | 1,155 mJ |
| Deep-sleep | 10 µA | 0.0003 mJ |

**Using deep-sleep between windows reduces idle energy by 10,000×** vs. staying active.

### 8.5 Connection Overhead Depends on Network Conditions

WiFi connection overhead varies with:
- Distance to AP
- Channel congestion
- DHCP lease renewal frequency
- TLS session resumption (or lack thereof)

Under poor conditions, connection overhead can be **10× higher** than the estimates above.

---

## 9. Falsifiability Criteria

### What Measurement Would Invalidate the Energy Claim?

The claim "local inference is more energy-efficient than raw upload" is **falsified** if:

```
E_infer + E_router + E_metadata_tx >= E_raw_tx + E_connection_overhead
```

**Specifically, if any of these are true:**
1. `E_infer` exceeds ~60 mJ (vs. raw upload at ~56 mJ)
2. Raw upload connection overhead is lower than estimated (e.g., persistent connections)
3. Inference model runs in < 10 ms (making the comparison close)

### Required Measurements to Validate or Invalidate

| Measurement | Pass threshold | Fail threshold |
|-------------|-----------------|----------------|
| ESP32-S3 inference energy (DS-CNN small) | < 60 mJ | >= 60 mJ |
| Raw upload total energy per window | < 56 mJ | >= 56 mJ |
| WiFi connection overhead | < 40 mJ | >= 40 mJ |

### Validation Protocol

```
1. Measure E_infer directly:
   - Run 100 inference cycles
   - Measure current at 3.3V rail
   - Integrate: E = V × I × t

2. Measure E_raw_tx directly:
   - Send 9 KB via WiFi to edge gateway
   - Measure total energy for TX + connection

3. Compare:
   - If E_infer + E_metadata_tx < E_raw_tx + E_connection: claim holds
   - Otherwise: claim is invalidated
```

---

## 10. Summary

| Metric | Value (estimate) | Confidence |
|--------|-------------------|------------|
| `E_sample` (per window) | ~5 mJ | Medium |
| `E_infer` (DS-CNN small) | ~15-50 mJ | **LOW — needs measurement** |
| `E_router` | ~0.07 mJ | High |
| `E_metadata_tx` (ESP-NOW) | ~0.03 mJ | Medium |
| `E_raw_tx` (WiFi, 9KB) | ~0.86 mJ | Medium |
| `E_connection_overhead` (WiFi) | ~30-65 mJ | **LOW — highly variable** |
| **E_raw (total)** | **~56 mJ** | **LOW** |
| **E_local (total)** | **~48 mJ** | **LOW** |

**Conclusion:** Local inference is estimated to use ~14% less energy than raw upload, driven primarily by the avoidance of WiFi connection overhead. **The estimate has wide uncertainty bounds; real board measurements are required to validate.**

---

## 11. Next Steps (Phase 4.1+)

1. **Power measurement setup**: Configure power meter and current probe
2. **Baseline measurement**: Measure ESP32-S3 active current during idle
3. **Inference profiling**: Run 100 DS-CNN inferences, measure average energy
4. **WiFi TX profiling**: Send raw data, measure total energy including connection
5. **Update this model with real values**

---

*Document version: 1.0 — Order-of-magnitude estimates only, not measurements.*
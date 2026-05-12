# Phase 4.23f Power Claim Boundary Matrix

## Source Data (Phase 4.23e — Windows PPK2 Active-Mode Measurements)

| Mode | Mean Current (mA) | Baseline | Delta (mA) | Delta (mW) |
|:-----|------------------:|:---------|-----------:|-----------:|
| IDLE_LED_OFF | 50.47 | — | — | — |
| IDLE_LED_WHITE | 52.42 | IDLE_LED_OFF | +1.95 | +6.43 |
| MODEL_LOOP | 64.75 | IDLE_LED_OFF | +14.28 | +47.11 |
| ESPNOW_TX_PERIODIC | 112.64 | IDLE_LED_OFF | +62.17 | +205.17 |
| ESPNOW_RX_PERIODIC | 111.79 | IDLE_LED_OFF | +61.32 | +202.37 |
| CW_GOSSIP_TX_PERIODIC | 112.87 | ESPNOW_TX_PERIODIC | +0.23 | +0.76 |
| CW_GOSSIP_RX_PERIODIC | 110.97 | ESPNOW_RX_PERIODIC | −0.82 | −2.71 |

**Measurement context:** 3.3 V, 3 runs per mode, active-mode 2-node topology on ESP32-S3.

---

## Paper-Ready Claims (Safe Wording)

### Claim 1: CW-Gossip TX introduces negligible average-current overhead vs raw ESP-NOW TX
- **Evidence:** CW_GOSSIP_TX_PERIODIC mean 112.87 mA vs ESPNOW_TX_PERIODIC mean 112.64 mA (delta +0.23 mA)
- **Safe wording:** "CW-Gossip TX incurs no measurable average-current increase over raw ESP-NOW TX"
- **Boundary:** Single measurement campaign; peak transient not used in claim
- **Status:** CLAIMABLE

### Claim 2: CW-Gossip RX introduces no measurable average-current overhead vs raw ESP-NOW RX
- **Evidence:** CW_GOSSIP_RX_PERIODIC mean 110.97 mA vs ESPNOW_RX_PERIODIC mean 111.79 mA (delta −0.82 mA, within noise)
- **Safe wording:** "CW-Gossip RX incurs no measurable average-current increase over raw ESP-NOW RX"
- **Boundary:** Single measurement campaign; RX current slightly lower but within stddev
- **Status:** CLAIMABLE

### Claim 3: LED white adds measurable idle current increment
- **Evidence:** IDLE_LED_WHITE mean 52.42 mA vs IDLE_LED_OFF mean 50.47 mA (delta +1.95 mA)
- **Safe wording:** "LED_WHITE state adds approximately +2 mA over LED_OFF idle"
- **Boundary:** Active-mode only; sleep-mode LED behavior not measured
- **Status:** CLAIMABLE

### Claim 4: Model inference loop adds +14 mA over idle
- **Evidence:** MODEL_LOOP mean 64.75 mA vs IDLE_LED_OFF mean 50.47 mA (delta +14.28 mA)
- **Safe wording:** "Model inference loop adds approximately +14 mA over idle baseline"
- **Boundary:** Active-mode only; inference energy per sample not derived here
- **Status:** CLAIMABLE

---

## Missing Evidence / Not Yet Claimed

| Item | Reason Not Yet Claimed | Severity |
|:-----|:-----------------------|:---------|
| CW-Gossip power saving vs other protocols | No comparative data against UDP, BLE, or TCP; only ESP-NOW baseline exists | HIGH |
| Sleep-mode power consumption | Active-mode measurements only; no sleep-mode data collected | HIGH |
| Real hardware consensus on real data | Host-simulation labeled SIMULATION_ONLY; no actual board 2-node consensus run | HIGH |
| Full ESP-IDF power measurement with instrumentation | Energy markers present in profiler code but no actual Joule measurement performed | MEDIUM |
| Long-duration stability (>1 hour) | No stress test or extended-run data; only 3-run short captures | LOW |
| BLE / UDP / TCP power comparison | Only ESP-NOW transport implemented; no comparative transport data | HIGH |

---

## Explicit Unsafe Wording Exclusions

The following wording patterns must NEVER appear in any paper-ready claim document or code comment for this phase:

| Unsafe Pattern | Reason |
|:---------------|:-------|
| "power saving" | Implies CW-Gossip saves power vs alternatives — not measured |
| "energy optimal" | No optimization target or Pareto analysis was performed |
| "lower power" | CW-Gossip RX is slightly lower than ESP-NOW RX, but within noise — not a design claim |
| "CW-Gossip saves power" | Not supported by any comparative measurement |
| "energy efficient" | No energy-per-bit or per-cycle efficiency analysis completed |
| "reduced power consumption" | CW-Gossip adds protocol overhead; this is a protocol correctness claim, not a power-efficiency claim |
| "low-power mode" | Only active-mode states measured; sleep/light-sleep not characterized |

---

## Claim Boundary Summary

- **Measured:** Active-mode average current, 3.3 V, 2-node ESP32-S3, CW-Gossip over ESP-NOW
- **NOT Measured:** Sleep modes, BLE, UDP, TCP, energy per inference cycle, long-term stability
- **Safe posture:** Describe CW-Gossip protocol overhead as "negligible" or "no measurable increase" — do not frame as an energy win

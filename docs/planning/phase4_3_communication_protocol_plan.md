# Phase 4.3 Communication Protocol Plan

**Date:** 2026-05-02
**Phase:** 4.3 - Partition Table Redesign + Communication Protocol Baseline
**Purpose:** Compare communication protocols for AutoRole multi-node router metadata transmission

---

## 1. Overview

AutoRole uses a multi-node architecture where each ESP32-S3 node transmits **router metadata** to a central aggregator. The router metadata payload is:

| Field | Size | Description |
|-------|------|-------------|
| `timestamp_ms` | 4 bytes | Millisecond timestamp |
| `seq_id` | 2 bytes | Sequence number |
| `node_id` | 1 byte | Node ID (0, 1, or 2) |
| `predicted_label` | 1 byte | Classification result |
| `confidence_q` | 2 bytes | Confidence (Q-format) |
| `margin_q` | 2 bytes | Margin (Q-format) |

**Total: 12 bytes/node**

With 3 nodes transmitting per aggregation round, the total payload per round is **36 bytes**.

This document compares the five candidate protocols across 10 dimensions to guide protocol selection for Phase 4.4.

---

## 2. Protocol Comparison Matrix

### 2.1 Payload Capacity

| Protocol | Max Payload | Notes |
|----------|-------------|-------|
| **ESP-NOW** | 250 bytes | ESP-NOW protocol limit; 16-250 bytes typical |
| **Wi-Fi UDP** | ~64 KB (MTU) | Limited by IP MTU (~1500 bytes with headers) |
| **Wi-Fi TCP/MQTT** | ~64 KB | TCP stream, MQTT at ~64KB max message |
| **BLE (nimble)** | ~512 bytes | ATT MTU typically 512 bytes on ESP32-S3 |
| **BLE Mesh** | ~384 bytes | Network PDU overhead reduces payload |

**Analysis**: All protocols easily accommodate the 36-byte router metadata payload. ESP-NOW's 250-byte limit is sufficient for current and future payloads (even with multi-hop aggregation).

### 2.2 Latency

| Protocol | Typical RTT | Variance | Notes |
|----------|-------------|----------|-------|
| **ESP-NOW** | ~1-2 ms | Low | Direct device-to-device, no ACK by default |
| **Wi-Fi UDP** | ~5-20 ms | Medium | Depends on AP distance, channel congestion |
| **Wi-Fi TCP** | ~10-30 ms | Medium-High | TCP handshake + retransmission overhead |
| **BLE** | ~20-50 ms | High | Connection-oriented, connection interval dependent |
| **BLE Mesh** | ~50-200 ms | High | Multi-hop relay, Friendship propagation delays |

**Analysis**: ESP-NOW has the lowest latency, critical for real-time router metadata aggregation. Wi-Fi UDP is acceptable for non-real-time firmware upload. BLE variants are too high-latency for the current 1-second aggregation cadence.

### 2.3 Throughput

| Protocol | Sustained Throughput | Notes |
|----------|---------------------|-------|
| **ESP-NOW** | ~1-5 Mbps (theoretical) | Limited by 2.4 GHz duty cycle and short-packet overhead |
| **Wi-Fi UDP** | Up to 10+ Mbps | Full 802.11b/g/n throughput available |
| **Wi-Fi TCP** | Up to 10+ Mbps | TCP overhead reduces effective throughput |
| **BLE** | ~1 Mbps | Bluetooth LE 4.2 throughput |
| **BLE Mesh** | ~100-500 Kbps | Shared medium, forwarding overhead |

**Analysis**: For the 36-byte payload (transmitted once per second), throughput is not a bottleneck. ESP-NOW's raw throughput is sufficient for all AutoRole use cases.

### 2.4 Setup Overhead

| Protocol | Pairing / Connection | Reconnection |
|----------|---------------------|-------------|
| **ESP-NOW** | Pre-configured peer MACs; no pairing needed | Immediate (no connection state) |
| **Wi-Fi UDP** | Must connect to AP via DHCP | Reconnect on AP change |
| **Wi-Fi TCP** | Must connect to AP + TCP handshake | Reconnect + retransmit |
| **BLE** | First-run pairing (secure/simple) | Connection interval re-establishment |
| **BLE Mesh** | Provisioning required (one-time, complex) | Friendship re-establishment on power loss |

**Analysis**: ESP-NOW has the lowest setup overhead — once peers are configured, communication begins immediately without connection state. BLE Mesh requires complex provisioning.

### 2.5 Power Implications

*Source: Espressif ESP32-S3 datasheet and Phase 4.0b energy research*

| Protocol | TX Current | RX Current | Idle/Sleep | Notes |
|----------|-----------|------------|------------|-------|
| **ESP-NOW** | ~120-150 mA (short range, +10 dBm) | ~80-100 mA | Same as deep-sleep (~10 uA) | No beacon/listening overhead |
| **Wi-Fi UDP** | ~280 mA (+20 dBm) | ~100 mA | Modem-sleep: 5-15 mA (DTIM dependent) | Full 802.11 stack active |
| **Wi-Fi TCP** | ~280 mA | ~100 mA | Modem-sleep: 5-15 mA | Similar to UDP power profile |
| **BLE** | ~50 mA (TX at 0 dBm) | ~30-40 mA | ~10-15 uA (deep-sleep) | Bluetooth LE has lower peak current |
| **BLE Mesh** | ~50 mA | ~30-40 mA + relay current | ~10-15 uA + friend current | Relay nodes consume more |

**Energy per 36-byte Router Metadata Packet (estimated at 3.3V)**:

| Protocol | TX Energy | Duration | Notes |
|----------|-----------|----------|-------|
| **ESP-NOW** | ~0.86 mJ | ~2 ms | Short-range TX at +10 dBm |
| **Wi-Fi UDP** | ~2.77 mJ | ~3 ms | TX at +20 dBm |
| **BLE** | ~0.33 mJ | ~2 ms | TX at 0 dBm, LE 1M PHY |

**Analysis**: BLE has the lowest TX energy per packet due to lower TX current and shorter range (0 dBm vs +10/+20 dBm). However, BLE's higher connection setup overhead and latency may negate this advantage for small, infrequent payloads.

### 2.6 Topology

| Protocol | Topology | Broadcast | Unicast | Mesh |
|----------|----------|----------|---------|------|
| **ESP-NOW** | Star (direct device-to-device) | Yes (broadcast MAC) | Yes (peer MAC) | No (but can relay manually) |
| **Wi-Fi UDP** | Star (via AP) | Yes (broadcast IP) | Yes (unicast IP) | No |
| **Wi-Fi TCP** | Star (via AP) | No | Yes | No |
| **BLE** | Star (connection-based) | No (use advertising) | Yes (connection) | No |
| **BLE Mesh** | Full mesh | Yes ( flooding) | Yes (unicast path) | Yes (managed flooding) |

**Analysis**: AutoRole's current architecture is a simple 3-node star (nodes to aggregator). ESP-NOW and Wi-Fi UDP both support this topology natively. BLE Mesh would support multi-hop but adds significant complexity.

### 2.7 Implementation Complexity

| Protocol | ESP-IDF Support | Code Size | External Dependencies |
|----------|----------------|-----------|------------------------|
| **ESP-NOW** | Native (esp_now.h) | Low (~200-400 lines) | esp_wifi (minimal) |
| **Wi-Fi UDP** | Native (lwIP/esp_netif) | Medium (~300-500 lines) | esp_wifi + esp_netif |
| **Wi-Fi TCP** | Native (lwIP/esp_netif) | Medium (~400-600 lines) | esp_wifi + esp_netif + TLS for MQTT |
| **BLE** | Native (NimBLE) | High (~600-1000 lines) | nimble_host, NimBLE stack |
| **BLE Mesh** | Native (esp_bluedroid) | Very High (~1000-2000 lines) | Full BLE host stack, provisioning |

**Analysis**: ESP-NOW has the lowest implementation complexity, making it ideal for Phase 4.x. BLE Mesh requires significant integration effort.

### 2.8 Reliability

| Protocol | Loss Rate | Retry Behavior | Notes |
|----------|-----------|---------------|-------|
| **ESP-NOW** | Low (unacknowledged) | No auto-retry by default | Optional ACK mode adds latency |
| **Wi-Fi UDP** | Medium (no delivery guarantee) | Application-level retry | Lost packets not resent |
| **Wi-Fi TCP** | Low (retransmit) | Automatic retransmission | Ordered delivery |
| **BLE** | Low (acknowledged) | L2CAP retransmission | Connection-oriented |
| **BLE Mesh** | Medium | Network-level retry (managed) | Flooding causes duplicate delivery |

**Analysis**: Wi-Fi TCP has the highest reliability (guaranteed delivery), but at the cost of higher latency. ESP-NOW's unacknowledged mode is acceptable for router metadata where occasional loss is tolerable (1 missed packet in 1000 is acceptable given confidence/margin fields).

### 2.9 Raw Upload Baseline Value

| Protocol | Metadata Overhead | Effective Payload Ratio |
|----------|-----------------|------------------------|
| **ESP-NOW** | 14-byte header (MAC + type + size) | ~72% (36/50 bytes) |
| **Wi-Fi UDP** | 28-byte IP/UDP header + 14-byte WLAN | ~45% (36/80 bytes with headers) |
| **Wi-Fi TCP** | 40-byte TCP/IP header + 14-byte WLAN | ~35% (36/80+ bytes) |
| **BLE** | 8-byte ATT header + 4-byte L2CAP | ~60% (36/60 bytes) |
| **BLE Mesh** | 12-byte mesh header + 8-byte access layer | ~35% (36/72 bytes) |

**Analysis**: ESP-NOW has the best payload efficiency due to minimal protocol overhead. Wi-Fi protocols have larger headers relative to the small 36-byte payload.

### 2.10 AutoRole Router Metadata Suitability

| Protocol | 12 bytes/node | 36 bytes/round | Score |
|----------|--------------|----------------|-------|
| **ESP-NOW** | Yes | Yes | Excellent |
| **Wi-Fi UDP** | Yes | Yes | Good |
| **Wi-Fi TCP/MQTT** | Yes | Yes | Good (for firmware upload) |
| **BLE** | Yes | Yes | Acceptable |
| **BLE Mesh** | Yes | Yes | Poor (latency too high) |

**All protocols can carry the AutoRole router metadata payload.** The choice depends on the weighted priorities:

1. **Latency** (critical for 1-second aggregation): ESP-NOW wins
2. **Power efficiency** (critical for battery): ESP-NOW wins for TX energy; BLE wins for idle current
3. **Implementation simplicity**: ESP-NOW wins
4. **Reliability** (not critical for metadata): All acceptable

---

## 3. Protocol-by-Protocol Summary

### 3.1 ESP-NOW (Currently Used in Phase 3.6/3.7)

**Pros:**
- Lowest latency (~1-2 ms RTT)
- Low implementation complexity
- No connection overhead
- Good payload efficiency
- Works without AP infrastructure
- Sufficient throughput for all AutoRole payloads

**Cons:**
- No guaranteed delivery (unacknowledged by default)
- Limited to 2.4 GHz band
- Max 250-byte payload
- No built-in routing/mesh (requires manual relay)
- Device must know peer MACs (compile-time configuration)

**Best for**: Real-time router metadata aggregation, battery-powered nodes, no-AP scenarios

### 3.2 Wi-Fi UDP

**Pros:**
- No connection overhead (like ESP-NOW but over IP)
- High throughput and payload capacity
- Works through standard AP infrastructure
- Familiar socket API (lwIP)
- Broadcast support

**Cons:**
- Higher power draw (~280 mA TX vs ~130 mA for ESP-NOW)
- Requires AP infrastructure
- Higher latency (~5-20 ms)
- More header overhead for small payloads
- Must handle DHCP / IP configuration

**Best for**: Firmware upload baseline, scenarios with existing Wi-Fi infrastructure

### 3.3 Wi-Fi TCP/MQTT

**Pros:**
- Guaranteed delivery
- High throughput
- Works through standard AP infrastructure
- MQTT provides pub/sub model (useful for multi-node)

**Cons:**
- Highest power draw
- Highest latency
- Connection setup overhead
- MQTT broker infrastructure needed
- Most header overhead for small payloads

**Best for**: Cloud connectivity, command/control, firmware over-the-air (FOTA)

### 3.4 BLE / NimBLE

**Pros:**
- Lower TX current than Wi-Fi (~50 mA vs ~280 mA)
- Standard Bluetooth ecosystem
- Pairing/security built-in
- Lower idle current in deep-sleep

**Cons:**
- Higher latency (~20-50 ms)
- Connection-oriented (setup overhead)
- Lower throughput (~1 Mbps)
- More complex than ESP-NOW (GATT services)
- Pairing required for first use

**Best for**: Scenarios where nodes must connect to a phone/gateway, longer range than ESP-NOW (up to 100m line-of-sight)

### 3.5 BLE Mesh / ESP-BLE-MESH

**Pros:**
- True mesh topology
- Multi-hop relay capability
- Large network scale (up to 4096 nodes)
- Standard Bluetooth ecosystem

**Cons:**
- Very high latency (~50-200 ms per hop)
- High implementation complexity
- Provisioning required
- Relay nodes consume more power
- Not suitable for 1-second real-time aggregation
- Significant memory footprint

**Best for**: Large-scale building automation, sensor networks with relaxed timing requirements

---

## 4. Decision Criteria for AutoRole

Given AutoRole's requirements:
- 3-node star topology
- 1-second aggregation cadence
- 36-byte router metadata per round
- Battery-powered nodes
- Real-time inference at edge

**Protocol Priority Ranking:**

| Priority | Protocol | Rationale |
|----------|----------|-----------|
| 1 | **ESP-NOW** | Lowest latency, lowest power for active TX, simplest implementation, sufficient for all payloads |
| 2 | **Wi-Fi UDP** | Good fallback when AP infrastructure is available, higher power but simpler than TCP/MQTT |
| 3 | **BLE** | Lower TX current than Wi-Fi but higher latency; good for phone-gateway scenarios |
| 4 | **Wi-Fi TCP/MQTT** | Firmware upload, cloud connectivity, not for real-time metadata |
| 5 | **BLE Mesh** | Not suitable for real-time 1-second aggregation |

---

## 5. Quantitative Comparison

### 5.1 Energy Per Round (3 nodes, 36 bytes/round, 1-second interval)

| Protocol | TX Energy/round | Idle Energy/round (1s) | Total Energy/round |
|----------|-----------------|------------------------|---------------------|
| **ESP-NOW** | ~0.86 mJ x 3 = 2.58 mJ | ~0.01 mJ (deep-sleep) | ~2.59 mJ |
| **Wi-Fi UDP** | ~2.77 mJ x 3 = 8.31 mJ | ~20 mJ (modem-sleep) | ~28.31 mJ |
| **BLE** | ~0.33 mJ x 3 = 0.99 mJ | ~0.01 mJ (deep-sleep) | ~1.00 mJ |

*Note: Wi-Fi idle energy dominates because modem-sleep with DTIM=3 averages ~5-8 mA even when idle. BLE deep-sleep is ~10-15 uA, so idle energy is negligible.*

### 5.2 Daily Energy Budget (2500 mAh battery, 3.3V)

| Protocol | Avg Current | Daily Energy | Battery Life |
|----------|------------|--------------|--------------|
| **ESP-NOW** (~2.6 mJ/round) | ~0.078 mA | ~6.7 mAh | ~14 days |
| **Wi-Fi UDP** (~28 mJ/round) | ~0.85 mA | ~73 mAh | ~34 hours |
| **BLE** (~1 mJ/round) | ~0.03 mA | ~2.6 mAh | ~40 days |

*Note: These estimates assume continuous 1-second aggregation. Actual duty cycle is lower (inference + transmission once per second, then deep-sleep).*

**Key insight**: BLE has lower active TX energy, but Wi-Fi's modem-sleep idle current (when connected to AP) is significant. If nodes spend most time in deep-sleep between inferences, the active TX energy dominates and ESP-NOW's ~2.6 mJ/round becomes competitive with BLE's ~1 mJ/round.

---

## 6. Implementation Notes

### 6.1 ESP-NOW Configuration

- Use broadcast peer `FF:FF:FF:FF:FF:FF` for simple two-node smoke
- Use unicast to specific peer MACs for multi-node
- Set channel explicitly for consistency
- Consider using `ESP_NOW_SEND_SUCCESS` callback for delivery confirmation
- Payload size: max 250 bytes

### 6.2 Wi-Fi UDP Configuration

- Requires `esp_netif` + `esp_wifi` + `lwIP`
- Connect to AP or use AP mode
- Create UDP socket with `socket(PF_INET, SOCK_DGRAM, 0)`
- Use `sendto()` / `recvfrom()` with destination address
- Broadcast: `inet_addr("255.255.255.255")`

### 6.3 BLE Configuration

- Use NimBLE stack (no Bluedroid needed for ESP32-S3)
- GATT server or client depending on role
- Connection interval affects latency
- For small payloads, consider BLE advertising (no connection needed) — up to 31 bytes

### 6.4 BLE Mesh Configuration

- Provisioning required (ECDSA key pair)
- Managed flooding for reliability
- Friend/Low-Power Node relationship for power saving
- Not recommended for latency-sensitive applications

---

## 7. References

- [ESP-NOW Guide (ESP-IDF)](https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/api-reference/network/esp_now.html)
- [Wi-Fi Guide (ESP-IDF)](https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/api-guides/wifi.html)
- [NimBLE Stack (ESP-IDF)](https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/api-reference/bluetooth/nimble.html)
- [ESP-BLE-MESH Guide](https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/api-reference/bluetooth/esp_ble_mesh.html)
- [Phase 4.0b Energy Literature](/docs/planning/phase4_0b_energy_literature.md)
- [SwarmSense Transport (ESP-NOW Implementation)](../../firmware/esp32s3_swarmsense/components/swarmsense_transport/)

---

## 8. Files Produced

| File | Purpose |
|------|---------|
| `swarmsense_transport_udp/` | Wi-Fi UDP skeleton component |
| `swarmsense_transport_udp.h` | UDP transport interface definition |
| `swarmsense_transport_udp_stub.c` | Stub (all functions return not-implemented) |
| `swarmsense_transport_udp/README.md` | Documentation for UDP baseline |

---

*Document produced by Partition Agent, Phase 4.3*

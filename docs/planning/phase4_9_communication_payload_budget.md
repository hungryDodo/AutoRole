# Phase 4.9 Communication and Payload Budget

## Transport Status

| Transport | Status | Notes |
|-----------|--------|-------|
| ESP-NOW | Production path | Metadata transfer working, 250B limit, role message 16B |
| UDP | Raw upload baseline | Stub implementation in mock transport |
| BLE/NimBLE | Stub | Not implemented |

### Transport Component Location
- Firmware transport: `firmware/esp32s3_swarmsense/components/swarmsense_transport/`
- Mock transport (ring buffer): `firmware/esp32s3_swarmsense/components/swarmsense_transport/swarmsense_transport.c`
- Max payload: 16 bytes (mock transport limit for testing)

### Existing Role Message Schema
```python
# swarm_sense/protocols/gossip/role_message.py
ROLE_PROTOCOL_MSG_SIZE = 16  # bytes
struct: node_id(1) + role_claim(1) + role_bid(float32) + auction_round(1) + padding(11)
```

## Role Message Payload Sizes

| Message Type | Size (bytes) | Notes |
|-------------|-------------|-------|
| Minimal role message | 16B | role_id + confidence + node_id + round |
| Class probability message | 8B | class + prob (if needed) |
| Role auction message | 16B | bid + role + node_id + round |

### Minimal Role Message Format (16 bytes)
```
Byte 0: node_id (uint8, 0-255)
Byte 1: role_claim (uint8, 0=WRIST, 1=CHEST, 2=ANKLE)
Bytes 2-5: role_bid (float32, little-endian)
Byte 6: auction_round (uint8, 0, 1, 2, or 3=DECIDED)
Bytes 7-15: padding (for future extensions / alignment)
```

### Extended Messages (for future use)
- Could extend to 32 bytes for multi-role bids
- Could add confidence interval (2 bytes) after role_bid

## Communication Experiment Plan

### 1. ESP-NOW Latency/Loss Measurement
**Purpose**: Characterize metadata round-trip under various conditions

**Test Protocol**:
- Send 16-byte role message from node A to node B
- Node B responds with 16-byte acknowledgment
- Measure round-trip time over 100 iterations
- Vary: indoor vs outdoor, line-of-sight vs obstructed, interference sources

**Expected Results**:
- Round-trip latency: ~1-5ms (ESP-NOW typical)
- Loss rate: <5% under normal conditions

**Acceptance Criteria**:
- P99 latency < 20ms
- Loss rate < 10% in normal indoor environment

### 2. UDP Raw Window Upload
**Purpose**: Baseline throughput measurement for raw sensor data upload

**Test Protocol**:
- Send 512-byte windows over UDP to gateway
- Measure throughput over 60-second window
- Vary: window size, inter-packet delay

**Expected Results**:
- UDP throughput: limited by ESP32 Wi-Fi (not the bottleneck)
- Expected: >1 Mbps sustained

**Acceptance Criteria**:
- Sustained throughput > 500 kbps
- No packet corruption (checksum validation)

### 3. BLE Metadata (Optional/Lower Priority)
**Purpose**: Evaluate BLE as fallback for metadata exchange

**Test Protocol**:
- Compare ESP-NOW vs BLE round-trip for 16-byte messages
- BLE GATT characteristic write/read

**Expected Results**:
- BLE latency typically higher than ESP-NOW
- BLE advantage: works with standard BLE central devices

**Acceptance Criteria**:
- BLE round-trip < 50ms (acceptable for role auction)
- Not required for Phase 4.9 completion

## Implementation Notes

### Role Auction Protocol
The two-round auction uses:
- Round 0: Nodes broadcast role claims + bid
- Round 1: Nodes submit updated bids based on competitors
- Round 2: Deterministic winner selection

This fits within 16-byte message constraint. Each round uses a single ESP-NOW transmission.

### Transport Abstraction Layer
The mock transport implementation in `swarmsense_transport.c` provides a ring buffer with:
- 8 entry capacity
- 16 bytes max per entry
- Suitable for testing role auction protocol

### Next Steps
1. Implement ESP-NOW actual transport layer (not mock)
2. Measure real-world latency/loss on actual hardware
3. Validate role message format fits in ESP-NOW 250-byte limit
4. Consider extending to 32-byte format for multi-role scenarios
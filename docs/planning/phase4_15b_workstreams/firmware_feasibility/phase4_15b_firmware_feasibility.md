# Phase 4.15b: Firmware Feasibility Report

## 1. gossip_message_t Verification (E1)

The struct in `firmware/main/swarmsense_transport.h` is verified:

```c
typedef struct __attribute__((packed)) {
    uint16_t sender_id;           // 2B
    uint32_t timestamp_ms;        // 4B
    uint8_t  current_role;        // 1B
    uint16_t role_confidence_fp16;// 2B
    uint16_t class_probs_fp16[6]; // 12B (6 * 2)
    uint16_t class_conf_fp16;     // 2B
    uint8_t  hmac_truncated[8];   // 8B
} gossip_message_t;               // total: 2+4+1+2+12+2+8 = 31B
static_assert(sizeof(gossip_message_t) == 31, "...");
```

Python verification confirms: 2+4+1+2+12+2+8 = **31 bytes** -- the static_assert passes.

## 2. ESP-NOW Payload Budget (E2)

| Metric | Value |
|--------|-------|
| ESP-NOW payload limit | 250 bytes |
| Our message size | 31 bytes |
| Utilization | 12.4% |

**ESP-NOW characteristics**:
- Broadcast supported: Yes (via ESP-NOW send to broadcast MAC address `FF:FF:FF:FF:FF:FF`)
- Delivery guarantee: No -- unreliable datagram broadcast
- No connection required (peer must be registered, but no handshake)
- Max peers: 20

This means gossip protocol must tolerate packet loss and implement its own retry/acquisition logic.

## 3. Partition Layout (E3)

From `firmware/partitions_autorole.csv`:

| Name | Type | Offset | Size | Hex |
|------|------|--------|------|-----|
| factory | app | 0x10000 | 0x300000 | 3MB |
| backbone_model | data | 0x310000 | 0x30000 | 192KB |
| role_heads | data | 0x340000 | 0x50000 | 320KB |
| role_registry | data | 0x390000 | 0x10000 | 64KB |

- **backbone_model**: CNN1D_SMALL ~35KB, 192KB available -> 5.5x margin
- **role_heads**: 7 heads x 1.55KB = 10.85KB, 320KB available -> 29x margin

## 4. Firmware Interface Classification (E4)

| File | Status | Notes |
|------|--------|-------|
| `firmware/main/swarmsense_transport.h` | IMPLEMENTED | Struct defined, static_assert enforces 31B |
| `firmware/main/float16_utils.h` | IMPLEMENTED | Static inline f32_to_f16, f16_to_f32, batch converters |
| `firmware/main/role_state_machine.c` | IMPLEMENTED | Full yield/winstreak logic, confirmed=false until streak reached |
| `firmware/main/autorole_model.h` | STUB | Interface only: model_init, model_invoke, model_switch_role declared |
| `firmware/main/autorole_memory.h` | STUB | Function declarations only (arena_alloc_internal, arena_alloc_psram, arena_free) |

## 5. Readiness Table

| Component | Status | Notes |
|-----------|--------|-------|
| gossip_message_t (31B) | IMPLEMENTED | Struct defined, sizeof verified, static_assert enforces 31B |
| ESP-NOW budget (31B/250B) | IMPLEMENTED | 12.4% of limit -- very comfortable |
| Partition layout | IMPLEMENTED | 192KB backbone, 320KB role_heads -- massive margins |
| float16 utils | IMPLEMENTED | Static inline funcs, batch converters, IEEE 754 compliant |
| role_state_machine | IMPLEMENTED | Yield/winstreak logic, confirmed flag, margin-based switching |
| model_init/invoke | STUB | Interface only, no TFLM integration |
| model_switch_role | STUB | Interface only, no TFLM integration |
| UART injection | NEEDS_BOARD | Real hardware test required to verify serial path |
| PSRAM arena | STUB | Memory allocation only, no ESP-IDF heap integration |
| Backbone TFLite | NEEDS_BOARD | .tflite conversion not yet done |
| Role-head TFLite | NEEDS_BOARD | .tflite conversion not yet done |
| ESP-NOW send/receive | NEEDS_BOARD | Wifi/ESP-NOW initialization, peer management not coded |

## 6. Key Findings

### Board-Ready (Can be unit-tested in isolation)
- gossip_message_t struct layout and sizing
- float16 conversion utilities
- Partition table sizing calculations
- Role state machine yield/winstreak logic
- ESP-NOW budget analysis

### Skeleton Code (Interface only, no underlying implementation)
- autorole_model.h: model_init(), model_invoke(), model_switch_role() -- no TFLM runtime
- autorole_memory.h: arena_alloc_internal(), arena_alloc_psram(), arena_free() -- no ESP-IDF heap calls
- No ESP-NOW send/receive implementation
- No wifi_init/sta_start

### Requires Windows Board Test (Cannot test in Linux container)
- UART injection path (serial to XTS-AES decryption to role classification)
- ESP-NOW actual send/receive round-trip
- PSRAM heap allocation and data retention
- TFLM model inference on ESP32-S3
- Flash write/read of role_registry

### Requires ESP-DL/TFLM Integration
- model_init: loading .tflite files into TFLM runtime on ESP32-S3
- model_invoke: running inference via tflite::MicroInterpreter
- model_switch_role: swapping active role-head weights in memory
- .tflite file generation from trained PyTorch models (not yet done)
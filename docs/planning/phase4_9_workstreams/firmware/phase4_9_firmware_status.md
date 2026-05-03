# Phase 4.9 Firmware Status Report

## Phase 4.9 Layer 0: Firmware Core Interface Framework

**Date:** 2026-05-03
**Status:** SKELETON IMPLEMENTATION - NOT READY FOR HARDWARE

---

## Implemented Interfaces

### D2: autorole_model.h / autorole_model.c
- `autorole_role_t` enum: 6 roles (INIT, SENSOR, EDGE, AGGREGATOR, BACKBONE, FALLBACK)
- `autorole_model_init()` - initializes model subsystem
- `model_load_backbone()` - **TODO**: returns ESP_ERR_NOT_SUPPORTED
- `model_switch_role()` - **TODO**: returns ESP_ERR_NOT_SUPPORTED (switches role state)
- `model_infer()` - stub implementation (returns zeros)
- `model_get_current_role()` - returns current role
- `model_role_name()` - returns static role name string

**Flash read: NOT IMPLEMENTED**

### D3: role_state_machine.h / role_state_machine.c
- `rsm_state_t` enum: INIT, SYNC, GENERAL, COMPETING, ASSIGNED, FALLBACK
- `role_sm_init()` - initializes state machine
- `role_sm_update()` - bidding logic:
  - margin threshold: 0.05 (5%)
  - Confirm after 3 consecutive wins
  - Fallback after 3 consecutive losses
- `role_sm_get_state()` - returns current state
- `role_sm_force_state()` - force state transition

### D4: swarmsense_transport.h / swarmsense_transport.c
- `gossip_message_t` packed struct: **31 bytes exactly**
  - sender_id (2B), timestamp_ms (4B), current_role (1B)
  - role_confidence (2B), class_probs[6] (12B), class_confidence (2B), hmac[8] (8B)
- `_Static_assert(sizeof(gossip_message_t) == 31)` enforced
- `transport_init()` - ESP-NOW stub, UDP/BLE returns ESP_ERR_NOT_SUPPORTED
- `transport_send_gossip()` - ESP-NOW stub
- `transport_recv_gossip()` - ESP-NOW stub (returns ESP_ERR_TIMEOUT)

### D5: autorole_memory.h / autorole_memory.c
- `autorole_memory_init()` - detects PSRAM availability
- `autorole_alloc_hot_arena()` - SRAM only (MALLOC_CAP_INTERNAL | MALLOC_CAP_DEFAULT)
- `autorole_alloc_cold_arena()` - PSRAM preferred, SRAM fallback
- `autorole_alloc_input_buffer()` - PSRAM preferred, SRAM fallback
- `autorole_free_cold_arena()` - heap_caps_free wrapper
- `autorole_memory_get_stats()` - returns allocation statistics
- `autorole_psram_available()` - boolean PSRAM detection

---

## Stubs and Placeholders

| Function | Status | Notes |
|----------|--------|-------|
| model_load_backbone() | STUB | Returns ESP_ERR_NOT_SUPPORTED |
| model_switch_role() | STUB | Updates state only, no Flash read |
| model_infer() | STUB | Returns zeros, no actual inference |
| transport_send_gossip() | STUB | Updates stats only |
| transport_recv_gossip() | STUB | Returns ESP_ERR_TIMEOUT always |
| UDP backend | STUB | Returns ESP_ERR_NOT_SUPPORTED |
| BLE backend | STUB | Returns ESP_ERR_NOT_SUPPORTED |

---

## Flash Budget (4MB Total)

| Partition | Size | Purpose |
|-----------|------|---------|
| nvs | 24KB (0x6000) | Non-volatile storage |
| phy_init | 4KB (0x1000) | PHY initialization data |
| factory | 3MB | Main application |
| backbone_model | 256KB | Backbone model weights |
| role_heads | 128KB | 6 role head models (~21KB each) |
| role_registry | 64KB | Role metadata + versioning |
| spare | 896KB | Reserved for expansion |

**Note:** 4MB is the ESP32-S3 WROOM module standard. Actual deployment may use 8MB or 16MB.

---

## PSRAM Policy

| Arena | Primary | Fallback | Use Case |
|-------|---------|----------|----------|
| HOT | SRAM | NONE | Active inference state |
| COLD | PSRAM | SRAM | Weights, intermediate buffers |
| INPUT | PSRAM | SRAM | Input tensors, profiling buffers |

**Detection:** `esp_heap_caps_get_free_size(MALLOC_CAP_SPIRAM) > 0`

---

## Build Risks

1. **Flash partition read** - TODO, cannot load actual models
2. **No actual inference** - model_infer() returns zeros
3. **No ESP-NOW integration** - stub only, no real mesh communication
4. **Partition layout untested** - not validated against actual flash geometry
5. **HMAC verification** - gossip_message_t has hmac field but no verification logic
6. **CONFIG_SPIRAM must be enabled** - PSRAM policy requires IDF menuconfig

---

## Board Test Needed

1. **PSRAM detection** - verify `autorole_psram_available()` returns correct value
2. **Memory allocation** - verify hot/cold arena behavior on target hardware
3. **Flash partition access** - verify partition table loads correctly
4. **ESP-NOW send/receive** - integrate with esp_now_send/esp_now_recv
5. **Partition_autorole.csv validation** - ensure no overlap with existing partitions

---

## Files Created

```
firmware/partitions_autorole.csv
firmware/esp32s3_swarmsense/main/autorole_model.h
firmware/esp32s3_swarmsense/main/autorole_model.c
firmware/esp32s3_swarmsense/main/role_state_machine.h
firmware/esp32s3_swarmsense/main/role_state_machine.c
firmware/esp32s3_swarmsense/main/swarmsense_transport.h
firmware/esp32s3_swarmsense/main/swarmsense_transport.c
firmware/esp32s3_swarmsense/main/autorole_memory.h
firmware/esp32s3_swarmsense/main/autorole_memory.c
docs/planning/phase4_9_workstreams/firmware/phase4_9_firmware_status.md
```

---

## Next Steps (Phase 4.9 Layer 1+)

1. Implement actual Flash partition reading for model_load_backbone()
2. Integrate ESP-NOW with transport_send/recv_gossip()
3. Add HMAC verification to gossip message
4. Implement actual inference in model_infer()
5. Add partition OTA update capability
6. Integrate role_state_machine with actual network messages

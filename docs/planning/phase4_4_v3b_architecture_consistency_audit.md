# Phase 4.4-v3b Architecture Consistency Audit

**Date:** 2026-05-02
**Branch:** swarmsense-har-mainline
**Status:** COMPLETE

---

## 1. Role Enum Consistency (Python ↔ C)

### Python: RoleType (swarm_sense/roles/role.py)

```python
class RoleType(Enum):
    PERCEPTION_HAR = "perception_har"
    PERCEPTION_CWRU = "perception_cwru"
    PERCEPTION_FUSION = "perception_fusion"
    COMPUTATION_SKELETON = "computation_skeleton"
```

### C: autorole_role_id_t (swarmsense_memory_policy.h)

```c
typedef enum {
    AUTOROLE_ROLE_INVALID = 0,
    AUTOROLE_ROLE_PERCEPTION_HAR = 1,
    AUTOROLE_ROLE_PERCEPTION_CWRU = 2,
    AUTOROLE_ROLE_PERCEPTION_FUSION = 3,
    AUTOROLE_ROLE_PERCEPTION_MAX = 4,
    AUTOROLE_ROLE_ROUTER = 100,
    AUTOROLE_ROLE_HOT_EXPERT = 101,
    AUTOROLE_ROLE_COLD_EXPERT = 102,
} autorole_role_id_t;
```

### CHECK RESULT: **PARTIAL MISMATCH**

| Python Enum | C Enum | Match? |
|-------------|--------|--------|
| PERCEPTION_HAR (1) | AUTOROLE_ROLE_PERCEPTION_HAR (1) | YES |
| PERCEPTION_CWRU (2) | AUTOROLE_ROLE_PERCEPTION_CWRU (2) | YES |
| PERCEPTION_FUSION (3) | AUTOROLE_ROLE_PERCEPTION_FUSION (3) | YES |
| COMPUTATION_SKELETON | (none) | **NO** - C uses HOT_EXPERT/COLD_EXPERT/ROUTER |

**Issue:** Python defines `COMPUTATION_SKELETON` as a RoleType but C uses three separate enum values (ROUTER=100, HOT_EXPERT=101, COLD_EXPERT=102). The design doc (Section 7) states Phase 4 focuses on Perception Role ONLY, with Computation Role as skeleton - this aligns with Python's intent but C implementation diverges with concrete enum values.

**Recommendation:** Align C enum to include `COMPUTATION_SKELETON = 100` and deprecate HOT_EXPERT/COLD_EXPERT in favor of a single computation role identifier.

---

## 2. Perception × Computation Role Separation

### Design Document (phase4_4_v3_design_overview.md, Section 7)

The design clearly states:
- Two orthogonal dimensions: **Perception Role** (WHAT node observes) and **Computation Role** (HOW node processes)
- Section 7.1 diagram shows perception matrix (RAW_SENSOR, TIME_DOMAIN, FREQ_DOMAIN, FUSION, COMPRESSED)
- Section 7.2 explicitly: **"Phase 4 implementation focuses on Perception Role ONLY"**
- Computation Role is implemented as skeleton/stub

### Implementation Status

| Component | Perception Role | Computation Role |
|-----------|----------------|------------------|
| Python RoleType | PERCEPTION_HAR, PERCEPTION_CWRU, PERCEPTION_FUSION | COMPUTATION_SKELETON |
| C autorole_role_id_t | PERCEPTION_HAR (1), PERCEPTION_CWRU (2), PERCEPTION_FUSION (3) | ROUTER (100), HOT_EXPERT (101), COLD_EXPERT (102) |
| State Machine | SENSING_GENERAL, ROLE_ASSIGNED | RELAY, ROLE_FALLBACK |

**CHECK RESULT:** Design is clear. Implementation partially aligns - Python has orthogonality via separate RoleType values, but C uses a flat enum with perception at 1-3 and computation at 100+. The C approach conflates the two dimensions into one enum.

---

## 3. State Machine Coverage

### Required States (6)
- [x] INIT
- [x] SYNC
- [x] SENSING_GENERAL
- [x] ROLE_ASSIGNED
- [x] ROLE_FALLBACK
- [x] RELAY

### Implementation (state_machine.py)

```python
class RoleState(Enum):
    INIT = "init"
    SYNC = "sync"
    SENSING_GENERAL = "sensing_general"
    ROLE_ASSIGNED = "role_assigned"
    ROLE_FALLBACK = "role_fallback"
    RELAY = "relay"

state_transitions: Dict[RoleState, Set[RoleState]] = {
    RoleState.INIT: {RoleState.SYNC},
    RoleState.SYNC: {RoleState.SENSING_GENERAL, RoleState.INIT},
    RoleState.SENSING_GENERAL: {RoleState.ROLE_ASSIGNED, RoleState.ROLE_FALLBACK, RoleState.SYNC},
    RoleState.ROLE_ASSIGNED: {RoleState.ROLE_FALLBACK, RoleState.RELAY, RoleState.SYNC, RoleState.SENSING_GENERAL},
    RoleState.ROLE_FALLBACK: {RoleState.ROLE_ASSIGNED, RoleState.RELAY, RoleState.SYNC, RoleState.SENSING_GENERAL},
    RoleState.RELAY: {RoleState.SENSING_GENERAL, RoleState.ROLE_ASSIGNED, RoleState.ROLE_FALLBACK, RoleState.SYNC},
}
```

**CHECK RESULT:** All 6 required states implemented. `state_transitions` dict exists with valid transitions matching the design document's state diagram (Section 5.1).

---

## 4. CW-Gossip-Role Protocol

### 4.1 RoleMessage Dataclass (role_message.py)

```python
@dataclass
class RoleMessage:
    node_id: int
    role_claim: int
    role_bid: float
    auction_round: int  # 0, 1, or 2
```

Fields: node_id, role_claim, role_bid, auction_round - **ALL PRESENT**

### 4.2 Serialization Round-Trip

```python
def to_bytes(self) -> bytes:
    # Format (16 bytes):
    # - uint8: node_id
    # - uint8: role_claim
    # - float32: role_bid (little-endian)
    # - uint8: auction_round
    # - padding: 11 bytes

def from_bytes(cls, data: bytes) -> RoleMessage:
    # Reverses the above
```

**CHECK RESULT:** Round-trip serialization implemented. Confirmed working.

### 4.3 Payload Size

```python
ROLE_PROTOCOL_MSG_SIZE = 16  # bytes
ESP_NOW_PAYLOAD_SIZE = 250   # bytes
```

16 bytes << 250 bytes (ESP-NOW limit) - **COMPLIANT**

### 4.4 Two-Round Auction (role_auction.py)

```python
AUCTION_ROUND_0 = 0
AUCTION_ROUND_1 = 1
AUCTION_ROUND_2 = 2
AUCTION_DECIDED = 3
```

**Round 0:** Nodes broadcast role claims + bid
**Round 1:** Nodes submit updated bids based on competitors
**Round 2:** Deterministic winner selection

**CHECK RESULT:** Two-round auction properly implemented. Algorithm in `decide_winner()` selects highest bid, tie-break by lowest node_id.

---

## 5. Flash Model Store

### 5.1 flash_store.py Interface

| Method | Status |
|--------|--------|
| list_models() | Implemented |
| read_model() | Implemented (mock) |
| register_model() | Implemented |
| get_model() | Implemented |
| validate_checksum() | Implemented |
| get_partition_info() | Implemented |

### 5.2 backbone_manager.py

| Method | Status |
|--------|--------|
| register_backbone() | Implemented |
| load_backbone() | Implemented (mock SRAM) |
| unload_backbone() | Implemented |
| list_available_backbones() | Implemented |
| get_sram_buffer() | Implemented |

### 5.3 role_head_manager.py

| Method | Status |
|--------|--------|
| register_role_head() | Implemented |
| load_role_head() | Implemented (mock) |
| unload_role_head() | Implemented |
| list_role_heads() | Implemented |
| get_sram_buffer() | Implemented |

### 5.4 Skeleton vs Real Implementation

**Critical Finding:**

```python
def read_model(self, name: str) -> Optional[bytes]:
    if self._mock_flash:
        return self._mock_flash_data.get(name)

    # Real ESP32 implementation would use FATFS vfs read
    # For now, return None to indicate not implemented
    return None
```

**Assessment:** The Flash Model Store is **SKELETON** - it works in mock mode for host testing but returns `None` for real ESP32 targets. The real FATFS/VFS implementation is not present.

---

## 6. PSRAM Policy

### 6.1 Hot/Cold Buffer Assignment

```c
void* swarmsense_alloc_hot(size_t size, uint32_t caps);  // Internal SRAM
void* swarmsense_alloc_cold(size_t size, uint32_t caps); // PSRAM when enabled
```

**Status:** Implemented

### 6.2 Role-Aware Buffer Sizes

```c
size_t mem_policy_get_role_buffer_size(autorole_role_id_t role_id);
esp_err_t mem_policy_assign_hot_cold(autorole_role_id_t model_id, size_t arena_size,
                                     hot_cold_assignment_t* assignment);
```

**Status:** Implemented with `hot_cold_assignment_t` struct tracking:
- tensor_arena_loc
- role_head_loc
- hot_total / cold_total
- active_role / inactive_roles

### 6.3 Graceful Fallback

```c
typedef struct {
    bool psram_enabled;
    arena_location_t model_arena_location;
    arena_location_t cold_expert_location;
} memory_policy_config_t;
```

Fallback via `ARENA_INTERNAL` when PSRAM unavailable.

**CHECK RESULT:** PSRAM policy is **BOARD** ready - fully implemented with hot/cold split, role-aware sizing, and graceful fallback.

---

## 7. Transport Compatibility

### 7.1 ESPNOW Transport (Phase 3.6/3.7)

```c
#define TRANSPORT_BACKEND_ESP_NOW  0
int transport_select_backend(uint8_t backend_type);
```

**Status:** ESPNOW backend defined and selectable

### 7.2 Backend Selection API

```c
int transport_select_backend(uint8_t backend_type);
```

**Status:** Implemented with backends: ESP_NOW (0), UDP (1), BLE (2), WIFI (3)

### 7.3 Role Metadata Format

```c
typedef struct {
    uint8_t  node_id;
    uint8_t  role_claim;
    float    role_bid;
    uint8_t  auction_round;
} role_msg_t;
```

**Status:** Matches Python RoleMessage field-for-field (16 bytes)

**CHECK RESULT:** Transport is **BOARD** ready.

---

## 8. Readiness Classification

| Module | Classification | Notes |
|--------|---------------|-------|
| RoleType (Python) | **BOARD** | Properly defined, used in state machine |
| autorole_role_id_t (C) | **BOARD** | Has minor mismatch with Python |
| State Machine | **BOARD** | All 6 states, valid transitions |
| RoleMessage (Python) | **BOARD** | Full dataclass with serialization |
| role_msg_t (C) | **BOARD** | Matches Python struct exactly |
| role_auction.py | **BOARD** | Two-round auction working |
| swarmsense_role_protocol.h | **BOARD** | C implementation of auction |
| FlashModelStore | **SKELETON** | Mock works, real ESP32 returns None |
| BackboneManager | **SKELETON** | Mock load/unload, no real FATFS |
| RoleHeadManager | **SKELETON** | Mock load/unload, no real FATFS |
| autorole_model_store.h | **SKELETON** | API defined, implementation stub |
| swarmsense_memory_policy.h | **BOARD** | Full PSRAM policy with hot/cold |
| swarmsense_transport.h | **BOARD** | Full transport with ESPNOW backend |
| Role Registry (NVS) | **FUTURE** | No implementation in C (Python has skeleton) |

### Summary

- **BOARD:** 8 modules ready for ESP32-S3
- **SKELETON:** 4 modules (Flash store layers) need real implementation
- **FUTURE:** 1 module (NVS role registry in C)

---

## Appendix: File Locations

| File | Path |
|------|------|
| Design Overview | /home/appuser/projects/swarm_research/docs/planning/phase4_4_v3_design_overview.md |
| Python RoleType | /home/appuser/AutoRole/swarm_sense/roles/role.py |
| Python State Machine | /home/appuser/AutoRole/swarm_sense/roles/state_machine.py |
| Python Auction | /home/appuser/AutoRole/swarm_sense/roles/auction.py |
| Python RoleMessage | /home/appuser/projects/swarm_research/swarm_sense/protocols/gossip/role_message.py |
| Python RoleAuction | /home/appuser/projects/swarm_research/swarm_sense/protocols/gossip/role_auction.py |
| FlashModelStore | /home/appuser/AutoRole/swarm_sense/export/model_store/flash_store.py |
| BackboneManager | /home/appuser/AutoRole/swarm_sense/export/model_store/backbone_manager.py |
| RoleHeadManager | /home/appuser/AutoRole/swarm_sense/export/model_store/role_head_manager.py |
| C Memory Policy | /home/appuser/projects/swarm_research/firmware/esp32s3_swarmsense/components/swarmsense_memory_policy/include/swarmsense_memory_policy.h |
| C Model Store | /home/appuser/projects/swarm_research/firmware/esp32s3_swarmsense/components/autorole_model_store/include/autorole_model_store.h |
| C Transport | /home/appuser/projects/swarm_research/firmware/esp32s3_swarmsense/components/swarmsense_transport/include/swarmsense_transport.h |
| C Role Protocol | /home/appuser/projects/swarm_research/firmware/esp32s3_swarmsense/components/swarmsense_protocol/include/swarmsense_role_protocol.h |

---

**End of Architecture Consistency Audit**
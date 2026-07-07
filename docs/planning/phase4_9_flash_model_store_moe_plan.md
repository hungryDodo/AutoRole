# Phase 4.9 Flash-as-Model-Store / MoE-Style Role Heads / PSRAM

**Date:** 2026-05-03
**Architectural Pattern:** Shared Backbone + Per-Role Heads (MoE-style)

## Architecture Overview

```
+------------------+     +------------------+
|   Flash Store    |     |   PSRAM (Cold)   |
|------------------|     |------------------|
| backbone_v1.bin  |     | role_head buffers|
| role_head_*.bin  |     | (fallback when   |
| role_registry    |     |  SRAM exhausted) |
+------------------+     +------------------+
         |                        |
         v                        v
+------------------+     +------------------+
|  SRAM (Hot)     |     | Inference Arena  |
|------------------|     |------------------|
| backbone + 1     |     | Active head only |
| role_head loaded|     | Backbone always  |
+------------------+     | present          |
                         +------------------+
```

## Shared Backbone + Role Heads Design

### Design Principles
1. **One backbone, many heads** — Backbone is shared across all roles
2. **Single active head** — Only one role head in SRAM at a time
3. **Cold storage in Flash** — Role heads stored in Flash, loaded on demand
4. **PSRAM as cold fallback** — When SRAM is exhausted, PSRAM holds inactive heads

### Model Hierarchy
```
Input Sensor Data
       |
       v
+------------------+
| Shared Backbone  |  (always in SRAM during inference)
| ~15KB quantized  |
+------------------+
       |
       v (features)
+------------------+
| Active Role Head |  (one of N role heads)
| ~3KB each        |
+------------------+
       |
       v
Classification / Output
```

## Flash Budget

| Component | Size (KB) | Location | Notes |
|-----------|-----------|----------|-------|
| backbone_v1 | ~15 | Flash | shared across all roles, loaded into SRAM arena |
| role_head_vision | ~3 | Flash | cold, loaded on switch |
| role_head_audio | ~3 | Flash | cold, loaded on switch |
| role_head_motion | ~3 | Flash | cold, loaded on switch |
| role_head_environment | ~3 | Flash | cold, loaded on switch |
| role_head_general | ~3 | Flash | cold, loaded on switch |
| role_registry | ~1 | Flash (NVS) | role_id -> model_name mapping |
| metadata | ~0.5 | Flash | headers, checksums |
| **Total** | **~32** | | well within 2MB Flash budget |

## PSRAM Hot/Cold Policy

| Storage Tier | State | Contents | Access Pattern |
|--------------|-------|----------|----------------|
| **SRAM (Hot)** | Always hot | Backbone weights + 1 active role head | Direct access, no loading |
| **PSRAM (Cold)** | Cold | Inactive role head buffers | Loaded from Flash on role switch |
| **Flash** | Persistent | All role head binaries, backbone | Read-only, loaded into PSRAM on miss |

**Policy:**
- PSRAM is used as a cache for role heads not currently in SRAM
- On role switch: evict current role head from SRAM -> load target to PSRAM -> copy to SRAM arena
- If PSRAM is full: LRU eviction of least-recently-used role head

## Role Switch Sequence

```
1. SAVE STATE     : Save current inference state (if needed)
2. EVICT CURRENT  : Write back current role head if dirty
3. LOAD HEAD      : Read target role head from Flash to PSRAM
4. REINIT ARENA   : Reset inference arena, reallocate for new head
5. UPDATE REGISTRY: Update role_registry with new active role
```

### Detailed Steps

```
a) model_store_read(current_head) -> write to PSRAM if dirty
b) model_store_read(target_head) -> load into PSRAM buffer
c) free(sram_arena)
d) alloc(sram_arena, backbone_size + target_head_size)
e) memcpy(backbone, sram_arena)
f) memcpy(target_head_from_psram, sram_arena + backbone_offset)
g) role_registry.active_role = target_role_id
```

## Existing Flash Store Implementation

| File | Purpose |
|------|---------|
| `swarm_sense/export/model_store/flash_store.py` | `FlashModelStore` class, partition sizes, mock FATFS |
| `swarm_sense/export/model_store/backbone_manager.py` | `BackboneManager` — loads backbone from Flash |
| `swarm_sense/export/model_store/role_head_manager.py` | `RoleHeadManager` — manages role heads |
| `swarm_sense/export/model_store/model_registry.py` | `ModelRegistry` — unified tracking + NVS |
| `firmware/esp32s3_swarmsense/components/autorole_model_store/autorole_model_store.c` | C stub implementation |

### C API (from autorole_model_store.c)
```c
// Partition sizes
static const size_t PARTITION_SIZES[] = {
    "factory": 3MB,        // profiler firmware
    "backbone_model": 1MB,
    "role_heads": 1MB,
    "role_registry": 64KB,
};

// Core API
int model_store_init(void);
int model_store_list(model_info_t *models, size_t max_models);
ssize_t model_store_read(const char *name, uint32_t offset, uint8_t *buffer, size_t size);
int model_store_get_info(const char *name, model_info_t *info);
int model_store_validate(const char *name);
```

## Memory Layout During Inference

```
SRAM (512KB total on ESP32-S3)
+------------------+ 0x3F000000
| Tensor Arena    |  ~200KB  (TFLM working memory)
+------------------+
| Backbone Weights|  ~15KB   (quantized int8)
+------------------+
| Role Head       |  ~3KB    (active head only)
+------------------+
| Model Metadata  |  ~2KB    (structs, checksums)
+------------------+
| Free            |  ~290KB  (app, networking, etc.)
+------------------+

PSRAM (8MB available)
+------------------+
| Cold Role Heads |  3KB x 5 inactive heads = ~15KB
+------------------+
| Profiling Data  |  (when enabled)
+------------------+
| Free            |  ~7.9MB
+------------------+
```

## Next Steps

1. **Wire up existing stub** — Connect `autorole_model_store.c` to real FATFS
2. **Profile role switch latency** — Measure Flash read speed for role head loading
3. **Implement PSRAM cache** — LRU cache in PSRAM for cold role heads
4. **Add checksums** — Validate role head integrity after load
5. **Test role switch sequence** — Verify state save/restore works correctly
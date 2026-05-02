# Phase 4.4-v3: AutoRole v3 PSRAM Hot/Cold Policy

## Overview

This document describes the AutoRole v3 PSRAM hot/cold memory policy extension for the ESP32-S3 SwarmSense firmware. This policy extends the Phase 4.3 basic PSRAM memory policy with role-aware hot/cold split for AutoRole perception roles.

## Memory Hierarchy

The ESP32-S3 has a three-tier memory hierarchy:

| Tier | Memory Type | Location | Characteristics |
|------|-------------|----------|----------------|
| Hot | Internal SRAM | 0x3FC00000-0x3FCFFFFF | ~284KB, fastest, latency-sensitive |
| Cold | External PSRAM | 0x3C000000-0x3CFFFFFF | 8MB, moderate latency |
| Persistent | Flash | 0x0 (mapped) | Slowest, for firmware/storage |

## AutoRole v3 Role Model

AutoRole v3 defines three perception roles plus system roles:

| Role ID | Name | Description | Latency Requirement |
|---------|------|-------------|---------------------|
| 1 | PERCEPTION_HAR | Human Activity Recognition | Critical |
| 2 | PERCEPTION_CWRU | CWRU bearing fault detection | Critical |
| 3 | PERCEPTION_FUSION | Multi-sensor fusion | Critical |
| 100 | ROUTER | Role routing logic | Low |
| 101 | HOT_EXPERT | Active expert model | Critical |
| 102 | COLD_EXPERT | Fallback expert model | Tolerant |

## Hot/Cold Split Strategy

### Hot Data (SRAM - Internal)

The following are always placed in internal SRAM:

- **Tensor arena** for the currently active role
- **Active role head weights** (one at a time)
- **Router metadata** (small, frequently accessed)
- **ESP-NOW communication buffers** (latency-sensitive)
- **Inference working memory** for active role

### Cold Data (PSRAM - External)

The following are placed in PSRAM when enabled:

- **Inactive role head weights** (HAR, CWRU, FUSION)
- **Tensor arena for inactive roles** (swapped as needed)
- **Profiling data buffers** (not latency-sensitive)
- **Fallback/OOM buffers** (cold reserve)
- **Input windows** (large, tolerant of latency)

### Flash (Persistent)

- **Model weights** (persistent storage)
- **Firmware** (bootloader, application)
- **Partition table**

## Memory Layout

### SRAM Layout (Hot - 284KB total)

```
0x3FC00000 +---------------------------+
            | IRAM (instructions)       | ~64KB
            +---------------------------+
            | DRAM (data)               | ~192KB
            +---------------------------+
            | Reserved (system)         | ~28KB
0x3FCFFFFF +---------------------------+
```

User-accessible SRAM: ~284KB for dynamic allocation.

### PSRAM Layout (Cold - 8MB total)

```
0x3C000000 +---------------------------+
            | tensor_arena             | 96KB (3 x 32KB arenas)
            +---------------------------+
            | role_heads_cold          | 48KB (3 x 16KB)
            +---------------------------+
            | profiling                | 4KB
            +---------------------------+
            | fallback                 | 8KB
            +---------------------------+
            | system_reserve           | ~16KB
            +---------------------------+
            | [available]              | ~7.8MB
0x3C7FFFFF +---------------------------+
```

## Buffer Size Budgets

### Per-Role Budgets (Default)

| Buffer Type | Hot (SRAM) | Cold (PSRAM) |
|-------------|------------|--------------|
| Role head weights | 8KB | 16KB |
| Tensor arena | Arena location varies | 32KB |
| Profiling | - | 4KB |
| Fallback | - | 8KB |

### Total Budget Calculation

For 3 perception roles with 1 active:

```
SRAM Usage (Hot):
  - Active tensor arena:     32KB
  - Active role head:        8KB
  - Router + buffers:        ~16KB
  - Total SRAM:              ~56KB

PSRAM Usage (Cold):
  - 2 inactive role heads:   32KB
  - Profiling:               4KB
  - Fallback:                8KB
  - Total cold:              ~44KB
```

## Role Head Loading Strategy

### Loading an Inactive Role (Cold → Hot)

1. Check SRAM availability for hot budget (8KB minimum)
2. If insufficient SRAM:
   - Attempt to evict other cold buffers
   - Fall back to PSRAM-only mode
3. Copy role head weights from PSRAM to SRAM
4. Update `g_role_head_location[]` to INTERNAL
5. Mark role as "hot standby"

### Unloading a Role (Hot → Cold)

1. Write back any dirty weights to PSRAM
2. Copy role head weights from SRAM to PSRAM
3. Update `g_role_head_location[]` to PSRAM
4. Free SRAM for other uses

### Role Switch Sequence

```
1. Old active role: Hot → Cold (unload)
2. New active role: Cold → Hot (load)
3. Update g_active_role
```

## API Reference

### Phase 4.3 Basic API (Preserved)

```c
esp_err_t swarmsense_memory_policy_init(const memory_policy_config_t* config);
void* swarmsense_alloc_hot(size_t size, uint32_t caps);
void* swarmsense_alloc_cold(size_t size, uint32_t caps);
esp_err_t swarmsense_get_memory_report(memory_report_t* report);
esp_err_t swarmsense_select_arena_location(const char* model_id, const char* role);
```

### Phase 4.4-v3 Role-Aware API

```c
// Get SRAM buffer size for a role
size_t mem_policy_get_role_buffer_size(autorole_role_id_t role_id);

// Assign hot/cold buffers for active role
esp_err_t mem_policy_assign_hot_cold(autorole_role_id_t model_id,
                                     size_t arena_size,
                                     hot_cold_assignment_t* assignment);

// Role head location management
arena_location_t mem_policy_get_role_head_location(autorole_role_id_t role_id);
esp_err_t mem_policy_set_role_head_location(autorole_role_id_t role_id,
                                             arena_location_t location);
bool mem_policy_is_role_head_cold(autorole_role_id_t role_id);

// Hot/cold totals
size_t mem_policy_get_hot_total(void);
size_t mem_policy_get_cold_total(void);

// Role configuration
uint8_t mem_policy_get_role_configs(role_buffer_config_t* configs,
                                    uint8_t max_count);
void mem_policy_reset_role_heads(void);

// Active role management
esp_err_t mem_policy_set_active_role(autorole_role_id_t role_id);
autorole_role_id_t mem_policy_get_active_role(void);
```

## Kconfig Options

```
CONFIG_AUTOROE_PSRAM_ENABLE=y           # Enable PSRAM support
CONFIG_AUTOROE_MODEL_ARENA_PSRAM=y      # Arena in PSRAM
CONFIG_AUTOROE_COLD_EXPERT_PSRAM=y      # Cold experts in PSRAM

CONFIG_SWARMSENSE_PSRAM_POLICY_ENABLED=y
CONFIG_SWARMSENSE_DEFAULT_ARENA_SIZE=32768
CONFIG_SWARMSENSE_HOT_BUDGET_PER_ROLE=8192
CONFIG_SWARMSENSE_COLD_BUDGET_PER_ROLE=16384
```

## Implementation Notes

### PSRAM Access Timing

PSRAM on ESP32-S3 at 80MHz has approximately:
- Read latency: ~10-20 cycles
- Write latency: ~20-40 cycles

This is 3-5x slower than internal SRAM for large transfers.

### Thread Safety

The memory policy is designed for single-threaded inference but should be called from a critical section when modifying role head locations during inference.

### Error Handling

- PSRAM allocation failure: Fall back to SRAM if available
- SRAM exhaustion: Return NULL, caller should handle gracefully
- Invalid role: Return 0/NULL with error log

## Testing

See `tests/test_phase4_4_v3_psram_policy.py` for:

- Role buffer size API tests
- Hot/cold assignment logic tests
- PSRAM policy analyzer estimates
- Kconfig values verification
- Phase 4.3 backward compatibility

## References

- ESP32-S3 Technical Reference Manual
- ESP-IDF Memory Architecture Documentation
- AutoRole Phase 4.3 Memory Policy

# Phase 4.4-v3: Role-Aware Scheduler Characterization Schema

**Date:** 2026-05-02
**Phase:** 4.4-v3 — Role-Aware Scheduler Characterization
**Purpose:** Extend Phase 4.3 characterization schema to support role-aware scheduling in AutoRole v3

---

## 1. Overview

Phase 4.4-v3 extends the Phase 4.3 black-box runtime characterization to support role-aware scheduling. This enables the scheduler to make informed decisions about role selection, backbone reuse, and memory allocation based on measured performance characteristics.

### 1.1 Key Extensions from Phase 4.3

| Extension | Description |
|-----------|-------------|
| **Role-aware profiling** | Backbone and role head profiled separately |
| **Memory hot/cold split** | Distinguishes arena hot memory from flash cold storage |
| **Role switch overhead** | Measures cost of switching between roles |
| **Flash model load time** | Measures time to load model from flash memory |

### 1.2 Role-Aware Scheduling Model

```
┌─────────────────────────────────────────────────────────────┐
│  Role-Aware Scheduler                                        │
│  - Selects role head based on task requirements               │
│  - Reuses backbone when possible                             │
│  - Manages role switching overhead                          │
└──────────────────┬──────────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────────┐
│  Backbone (Shared)                                           │
│  - Feature extraction shared across roles                    │
│  - Profiled separately: backbone_inference_us               │
└──────────────────┬──────────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────────┐
│  Role Head (Per-Role)                                        │
│  - Task-specific head (classifier, detector, etc.)          │
│  - Profiled separately: role_head_inference_us              │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Role-Aware Profiling

### 2.1 Role Types

| Role Type | Description | Typical Use Case |
|-----------|-------------|------------------|
| `classifier` | Activity/gesture classification | HAR classification |
| `detector` | Anomaly/spike detection | Fall detection, rare events |
| `anomaly` | Outlier detection | Sensor fault detection |
| `encoder` | Feature encoding | Dimensionality reduction |
| `decoder` | Sequence decoding | Sequence-to-sequence tasks |
| `fusion` | Multi-modal fusion | Sensor fusion |

### 2.2 Profiling Each Role Head

Each role head is profiled independently with:

| Field | Description |
|-------|-------------|
| `backbone_inference_us` | Time for backbone inference only |
| `role_head_inference_us` | Time for role head inference only |
| `total_inference_us` | Total time = backbone + role head |
| `arena_peak_bytes` | Peak arena memory during role execution |
| `flash_read_bytes` | Flash data read during role execution |

### 2.3 Backbone Reuse Optimization

When the scheduler reuses a backbone across consecutive role switches:

```
Without reuse: backbone + role_A → backbone + role_B
With reuse:    backbone + role_A → role_B (backbone reused)
```

**Potential savings**: role_switch_overhead_us when switching between roles with the same backbone.

---

## 3. Memory Characterization

### 3.1 Hot/Cold Memory Split

| Memory Type | Description | Profiling Field |
|-------------|-------------|-----------------|
| **Hot (SRAM/PSRAM)** | Active tensor arena | `arena_peak_bytes` |
| **Cold (Flash)** | Model weights, static data | `flash_read_bytes` |

### 3.2 Arena Peak Characterization

The arena peak represents the maximum tensor arena memory used during inference. This is critical for:

- Memory allocation planning
- PSRAM vs SRAM placement decisions
- Multi-role concurrent execution limits

### 3.3 Flash Read Characterization

Flash read bytes measure the amount of data transferred from flash during inference. This is important for:

- Flash bandwidth budgeting
- Power consumption estimation
- Duty cycle optimization

---

## 4. Latency Characterization

### 4.1 Inference Latency

| Metric | Description | Percentile |
|--------|-------------|------------|
| `invoke_latency_p50` | Median inference time | 50th |
| `invoke_latency_p95` | 95th percentile inference time | 95th |
| `invoke_latency_p99` | 99th percentile inference time | 99th |

### 4.2 Role Switch Overhead

When switching between roles with different role heads:

```
role_switch_overhead_us = time to reconfigure role head
                         + cache invalidation
                         + state reset
```

Typical values:
- TFLM+ESP-NN: ~500us
- ESP-DL+ESP-PPQ: ~800us

### 4.3 Flash Model Load Time

Time to load a model from flash memory:

```
flash_model_load_us = flash_read_bytes / flash_bandwidth
```

Typical values:
- 50KB model: ~5000us (5ms)
- 100KB model: ~10000us (10ms)

---

## 5. Communication Characterization

### 5.1 Role Metadata Overhead

When using role-aware scheduling, metadata overhead includes:

| Component | Size | Frequency |
|-----------|------|-----------|
| Role ID | 4 bytes | Per inference |
| Role type | 2 bytes | Per inference |
| Backbone ID | 4 bytes | On backbone switch |

### 5.2 Protocol Implications

The scheduler must account for:
- Additional metadata bytes per window
- Backbone ID changes requiring protocol updates
- Role type validation to prevent mismatches

---

## 6. Schema Field Definitions

### 6.1 Role-Aware Fields (Phase 4.4-v3 Extensions)

| Field | Type | Unit | Description |
|-------|------|------|-------------|
| `role_id` | string | - | Unique role identifier, e.g. `role_classifier_01` |
| `role_type` | string | - | Role type from ROLE_TYPES enum |
| `backbone_inference_us` | float | microseconds | Backbone inference time |
| `role_head_inference_us` | float | microseconds | Role head inference time |
| `total_inference_us` | float | microseconds | Total = backbone + role head |
| `arena_peak_bytes` | int | bytes | Peak tensor arena memory |
| `flash_read_bytes` | int | bytes | Flash data read |
| `role_switch_overhead_us` | float | microseconds | Role switch overhead |
| `flash_model_load_us` | float | microseconds | Time to load model from flash |

### 6.2 Complete Schema Fields

All fields from Phase 4.3 (26 fields) plus Phase 4.4-v3 extensions (9 fields) = 35 total fields.

See `swarm_sense/analysis/role_aware_profile_schema.py` for the complete field list.

---

## 7. Runtime Support

### 7.1 TFLM+ESP-NN

| Characteristic | Value |
|----------------|-------|
| Arena allocation | Dynamic via MicroInterpreter |
| Role switch overhead | ~500us |
| Flash bandwidth | ~10MB/s |
| PSRAM support | Yes |

### 7.2 ESP-DL+ESP-PPQ

| Characteristic | Value |
|----------------|-------|
| Arena allocation | Static pre-allocated |
| Role switch overhead | ~800us |
| Flash bandwidth | ~10MB/s |
| PSRAM support | Yes |

---

## 8. Relationship with Scheduler

### 8.1 Cost Model Inputs

The role-aware characterization feeds into the scheduler cost model:

```
role_cost = w_backbone * backbone_inference_us
           + w_role_head * role_head_inference_us
           + w_switch * role_switch_overhead_us
           + w_memory * arena_peak_bytes
           + w_flash * flash_read_bytes
```

### 8.2 Scheduler Decisions

Based on characterization:

| Decision | Input |
|----------|-------|
| Role selection | `role_head_inference_us` by role type |
| Backbone reuse | `role_switch_overhead_us` vs full inference |
| Memory allocation | `arena_peak_bytes` |
| Flash budgeting | `flash_read_bytes`, `flash_model_load_us` |

---

## 9. Measurement Protocol

### 9.1 Role-Aware Profiling

```python
# Pseudocode for role-aware profiling
characterizer = RuntimeCharacterizer(runtime="TFLM+ESP-NN")

profile = characterizer.profile_model(
    model_id="dscnn_h64_k7_b2",
    model_config={"channels": 64, "blocks": 2, "kernel_size": 7},
    role_ids=["role_classifier_01", "role_detector_01"],
    role_types=["classifier", "detector"],
)

# Access role-specific profiles
for role_profile in profile.role_profiles:
    print(f"Role {role_profile.role_id}:")
    print(f"  Backbone: {role_profile.backbone_inference_us} us")
    print(f"  Role head: {role_profile.role_head_inference_us} us")
    print(f"  Total: {role_profile.total_inference_us} us")
```

### 9.2 CSV Output

Role-aware profiles are written to CSV using the schema in `role_aware_profile_schema.csv`.

---

## 10. Implementation

See:
- `swarm_sense/analysis/role_aware_profile_schema.py` — Role-aware schema management
- `swarm_sense/analysis/runtime_characterization_v3.py` — Black-box runtime characterizer
- `docs/planning/templates/role_aware_profile_schema.csv` — CSV template

---

*Document created by scheduler-schema-agent for Phase 4.4-v3*
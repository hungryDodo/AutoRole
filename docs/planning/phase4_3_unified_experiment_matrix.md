# Phase 4.3 Unified Experiment Matrix

**Date:** 2026-05-02
**Phase:** 4.3 — Scheduler Characterization
**Purpose:** Consolidated experiment matrix for characterizing TFLM and ESP-DL runtimes

---

## 1. Overview

This document consolidates all characterization experiments for Phase 4.3, mapping model variants to runtime measurements and NAS cost model inputs.

---

## 2. Model Family Search Space

### 2.1 Architectures

| Architecture | Description | Key Params |
|--------------|-------------|------------|
| **CNN1D** | Conv1D → ReLU → Conv1D → ReLU → GAP → Dense | hidden_channels, kernel_sizes |
| **DS-CNN** | DWConv → PWConv → DWConv → PWConv → GAP → Dense | hidden_channels, blocks, kernel_sizes |

### 2.2 Search Space Dimensions

| Parameter | Variants |
|-----------|----------|
| hidden_channels | 16, 32, 64, 128 |
| kernel_sizes | 3, 5, 7, 11 |
| blocks (DS-CNN) | 1, 2, 3 |
| pooling | none, MaxPool1d(2), AvgPool1d(2) |
| input_channels | 3, 9 |
| window_size | 256, 512, 1024 |
| num_classes | 6, 13, 18 |
| dtype | float32, int8, uint8 |

### 2.3 Baseline Variants

| Variant | Architecture | hidden_channels | blocks | kernel_sizes | Notes |
|---------|--------------|------------------|--------|--------------|-------|
| **cnn1d_tiny** | CNN1D | 16 | N/A | 7 | ~2K params |
| **cnn1d_small** | CNN1D | 32 | N/A | 7,5 | ~4K params, board-proven |
| **dscnn_tiny** | DS-CNN | 16 | 1 | 7 | ~5K params |
| **dscnn_small** | DS-CNN | 32 | 2 | 7,5 | ~10K params |
| **dscnn_large** | DS-CNN | 64 | 3 | 7,5,3 | ~50K params |

---

## 3. Characterization Schema

### 3.1 Primary Fields

| Field | Type | Source |
|-------|------|--------|
| `model_id` | string | Auto-generated from config |
| `architecture` | string | CNN1D or DS-CNN |
| `variant` | string | Named variant or auto |
| `input_shape` | list[int] | [B, window, channels] |
| `num_classes` | int | Dataset-dependent |
| `dtype` | string | float32, int8, uint8 |
| `quantization` | string | none, dynamic, post-training |
| `params` | int | Model parameter count |

### 3.2 Size Fields

| Field | Type | Units | Notes |
|-------|------|-------|-------|
| `tflite_size` | float | KB | TFLite flatbuffer |
| `espdl_size` | float | KB | ESP-DL model file |
| `c_array_size` | float | KB | C array weights |
| `binary_size` | float | KB | Firmware bin increment |
| `largest_tensor` | int | bytes | Largest intermediate tensor |
| `estimated_peak_activation` | int | bytes | Upper bound activation memory |

### 3.3 TFLM Measurement Fields

| Field | Type | Units | Notes |
|-------|------|-------|-------|
| `tflm_min_arena` | int | bytes | Minimum successful arena |
| `tflm_allocate_success` | bool | 0/1 | Allocation succeeded |
| `tflm_invoke_us` | float | us | Inference latency |

### 3.4 ESP-DL Measurement Fields

| Field | Type | Units | Notes |
|-------|------|-------|-------|
| `espdl_internal_ram` | int | bytes | Internal RAM usage |
| `espdl_psram` | int | bytes | PSRAM usage |
| `espdl_invoke_us` | float | us | Inference latency |

### 3.5 System Measurement Fields

| Field | Type | Units | Notes |
|-------|------|-------|-------|
| `free_heap` | int | bytes | Free heap before inference |
| `psram_used` | int | bytes | PSRAM allocated |
| `protocol_bytes` | int | bytes | Per-window TX bytes |
| `op_list` | list[str] | - | TFLM ops in model |

### 3.6 Accuracy Fields

| Field | Type | Range | Notes |
|-------|------|-------|-------|
| `accuracy` | float | 0-1 | Classification accuracy |
| `macro_f1` | float | 0-1 | Macro F1 score |
| `notes` | string | - | Free-form notes |

---

## 4. Experiment Matrix

### 4.1 TFLM Characterization Experiments

| Exp ID | Model Variant | dtype | Expected tflm_min_arena | Expected invoke_us | Status |
|--------|--------------|-------|------------------------|-------------------|--------|
| TFLM-001 | cnn1d_tiny float32 | fp32 | ~32KB | ~50ms | TODO |
| TFLM-002 | cnn1d_small float32 | fp32 | ~64KB | ~87ms | DONE (board-proven) |
| TFLM-003 | cnn1d_small int8 | int8 | ~32KB | ~30ms | TODO |
| TFLM-004 | dscnn_tiny float32 | fp32 | ~64KB | ~60ms | TODO |
| TFLM-005 | dscnn_small float32 | fp32 | FAIL (>295KB peak) | N/A | Blocked |
| TFLM-006 | dscnn_small int8 | int8 | ~74KB | ~40ms | TODO |
| TFLM-007 | dscnn_large int8 | int8 | ~150KB | ~80ms | TODO |

### 4.2 ESP-DL Characterization Experiments

| Exp ID | Model Variant | dtype | Expected espdl_internal_ram | Expected invoke_us | Status |
|--------|--------------|-------|-----------------------------|--------------------|--------| 
| ESPDL-001 | cnn1d_tiny float32 | fp32 | TBD | TBD | TODO |
| ESPDL-002 | cnn1d_small float32 | fp32 | TBD | TBD | TODO |
| ESPDL-003 | dscnn_tiny float32 | fp32 | TBD | TBD | TODO |
| ESPDL-004 | dscnn_small int8 | int8 | TBD | TBD | TODO |

### 4.3 Binary Size Experiments

| Exp ID | Model Variant | dtype | tflite_size | binary_size | Status |
|--------|--------------|-------|-------------|-------------|--------|
| BIN-001 | cnn1d_small fp32 | fp32 | ~15KB | ~987KB | DONE |
| BIN-002 | dscnn_small fp32 | fp32 | ~40KB | ~980KB | DONE |
| BIN-003 | cnn1d_small int8 | int8 | ~8KB | TBD | TODO |
| BIN-004 | dscnn_small int8 | int8 | ~20KB | TBD | TODO |

---

## 5. NAS Cost Model Inputs

### 5.1 Cost Model Variables

| Variable | Source | Range |
|----------|--------|-------|
| `num_params` | Model metadata | 2K - 50K |
| `estimated_peak_activation` | Graph analysis | 16KB - 300KB |
| `tflm_min_arena` | Board measurement | 32KB - 192KB |
| `tflm_invoke_us` | Board measurement | 30ms - 100ms |
| `binary_size` | Build measurement | 500KB - 1.5MB |
| `accuracy` | On-device validation | 0.5 - 0.95 |

### 5.2 Hard Constraints

| Constraint | Bound | Source |
|------------|-------|--------|
| Arena limit | tflm_min_arena <= 196KB | ESP32-S3 internal DRAM |
| Latency budget | tflm_invoke_us <= 100ms | System budget (leaves time for ESP-NOW) |
| Binary budget | binary_size <= 1.5MB | Partition table |
| Communication | protocol_bytes <= 12 | Protocol spec |

### 5.3 Cost Function

```
cost = w_latency * tflm_invoke_us
     + w_memory * tflm_min_arena
     + w_binary * binary_size
     + w_error * (1 - accuracy)
```

Calibrated weights: `w_latency`, `w_memory`, `w_binary`, `w_error`

---

## 6. Closed-Loop Integration

### 6.1 Loop Steps

1. **NAS generates** candidate architecture (channels, blocks, kernels)
2. **Graph analyzer** computes `estimated_peak_activation` (server-side)
3. **Pre-filter** candidates exceeding arena/latency constraints
4. **Model export** generates TFLM + ESP-DL variants
5. **Board profiler** measures `tflm_invoke_us`, `tflm_min_arena`, `binary_size`
6. **Cost model** calibrated with real measurements
7. **Router/system** uses cost model for role selection
8. **Loop** returns to NAS with updated cost model

### 6.2 Data Products

| Product | File | Usage |
|---------|------|-------|
| Profile CSV | `swarm_sense/analysis/profiles.csv` | Cost model training |
| Schema | `docs/planning/templates/model_profile_schema.csv` | CSV template |
| Analyzer | `swarm_sense/analysis/tflite_memory_analyzer.py` | Peak memory estimation |

---

## 7. Implementation Files

| File | Purpose |
|------|---------|
| `swarm_sense/analysis/model_profile_schema.py` | CSV schema management |
| `swarm_sense/analysis/profile_table.py` | Profile table wrapper |
| `swarm_sense/analysis/tflite_memory_analyzer.py` | TFLite memory analysis |
| `docs/planning/templates/model_profile_schema.csv` | CSV template |

---

*Document created by scheduler-characterization-agent for Phase 4.3*

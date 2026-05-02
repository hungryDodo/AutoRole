# Phase 4.3: Scheduler Characterization Layer

**Date:** 2026-05-02
**Phase:** 4.3 — Scheduler Characterization
**Purpose:** Define characterization methodology for TFLM and ESP-DL as black/gray-box runtimes

---

## 1. Overview

Both TFLM (TensorFlow Lite for Microcontrollers) and ESP-DL (Espressif Deep Learning) are treated as opaque runtime targets. This layer defines:

- Controllable vs uncontrollable boundaries per runtime
- What we can measure from the outside
- A systematic model family for black-box reverse-engineering
- How characterization feeds into NAS and the cost model

---

## 2. TFLM Controllable vs Uncontrollable Boundaries

### 2.1 Controllable (User/Build-Time)

| Boundary | Description |
|----------|-------------|
| **Graph structure** | Model architecture (layers, channels, kernel sizes, blocks) |
| **dtype** | float32, int8, uint8 quantization |
| **Arena size** | `tflite::MicroMutableOpResolver` + `tflite::MicroInterpreter` arena allocation |
| **Op resolver** | Which ops are registered (affects binary size and available kernels) |
| **PSRAM placement** | Whether tensor arena is placed in PSRAM or SRAM |
| **Model selection** | Which model is flashed onto the device |
| **Input shape** | Window size, number of sensor channels |

### 2.2 Uncontrollable (Runtime Internal)

| Boundary | Description |
|----------|-------------|
| **Kernel internal schedule** | How individual kernels schedule their compute |
| **Memory planner internals** | How the arena allocator packs tensors (opaque unless recording allocator available) |
| **Op fusion decisions** | Which fusions the converter applies |
| **Quantization granularity** | Per-tensor vs per-channel (determined by converter) |

### 2.3 What We Can Measure (TFLM)

| Metric | Method | Notes |
|--------|--------|-------|
| **Arena usage** | Difference in arena pointer before/after allocation | Needs custom allocator or inspection |
| **Heap delta** | `heap_caps_get_free_size` before/after inference | Monotonic increase = peak activation |
| **Invoke latency** | `uint64_t start = esp_timer_get_time_us()` around `interpreter->Invoke()` | Microseconds |
| **Op support** | Whether `interpreter->Invoke()` returns `kTfLiteOk` | Binary success/failure |
| **Binary size** | Size of `.bin` file or `.tflite` flatbuffer | kilobytes |
| **Model size** | `.tflite` flatbuffer size | kilobytes |

---

## 3. ESP-DL Controllable vs Uncontrollable Boundaries

### 3.1 Controllable (User/Build-Time)

| Boundary | Description |
|----------|-------------|
| **Model selection** | Which model is compiled for ESP-DL |
| **dtype** | FP32 or INT8 quantization |
| **Memory placement hints** | `ESP_DL_MEM_ALLOC_*` hints for PSRAM vs SRAM |
| **Input shape** | Window size, channel count |

### 3.2 Uncontrollable (Runtime Internal)

| Boundary | Description |
|----------|-------------|
| **Memory planner** | Internal ESP-DL memory allocator behavior |
| **Kernel scheduling** | How ESP-DL schedules ops internally |
| **Op support matrix** | Which layers are supported on ESP-DL |
| **Quantization recipe** | How ESP-DL converts FP32 to INT8 |

### 3.3 What We Can Measure (ESP-DL)

| Metric | Method | Notes |
|--------|--------|-------|
| **Internal RAM** | `ESP_DL_Get_Memory_Usage()` or similar API | Bytes |
| **PSRAM usage** | `heap_caps_get_allocated_size` for PSRAM allocations | Bytes |
| **Invoke latency** | `esp_timer_get_time_us()` around `model.run()` | Microseconds |
| **Op support** | Whether `model.run()` completes without error | Binary success/failure |
| **Binary size** | Combined `.bin` + model weights size | Kilobytes |

---

## 4. Black-Box Characterization Method

### 4.1 Design of Model Family

To reverse-engineer runtime preferences, we sweep a structured model family:

| Parameter | Variants |
|-----------|----------|
| **Architecture** | CNN1D, DS-CNN |
| **Hidden channels** | 16, 32, 64, 128 |
| **Kernel sizes** | 3, 5, 7, 11 |
| **Blocks** | 1, 2, 3 (DS-CNN only) |
| **Pooling** | None, MaxPool1d(2), AvgPool1d(2) |
| **Input channels** | 3, 9 |
| **Window size** | 256, 512, 1024 |
| **Num classes** | 6, 13, 18 |

Total: ~200+ model variants across all combinations.

### 4.2 Conversion Pipeline

```
PyTorch model (torch.nn.Module)
    → TorchScript trace
        → TFLite flatbuffer (TFLM target)
        → ESP-DL model (ESP-IDF target)
```

### 4.3 Measurements Per Model

| Field | Description |
|-------|-------------|
| `tflite_size` | `.tflite` flatbuffer size (KB) |
| `espdl_size` | ESP-DL model size (KB) |
| `c_array_size` | Model weights as C array (KB) |
| `binary_size` | Total firmware binary size increment (KB) |
| `op_list` | List of TFLM ops used in the model |
| `largest_tensor` | Size of largest intermediate tensor (bytes) |
| `estimated_peak_activation` | Upper bound on activation memory |
| `tflm_min_arena` | Minimum arena size that succeeds |
| `tflm_allocate_success` | Whether allocation succeeded |
| `tflm_invoke_us` | Inference time on TFLM target |
| `espdl_internal_ram` | ESP-DL internal RAM usage |
| `espdl_psram` | ESP-DL PSRAM usage |
| `espdl_invoke_us` | Inference time on ESP-DL target |

### 4.4 Reverse-Engineering Goals

1. **Arena scaling**: How does TFLM arena grow with channels/blocks?
2. **Op support boundaries**: Which kernel sizes / channel counts break ESP-DL?
3. **Quantization sensitivity**: Does INT8 save memory without losing accuracy?
4. **Binary size vs accuracy**: Pareto frontier for the cost model

---

## 5. Relationship with NAS

### 5.1 Closed-Loop Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  NAS Search                                                  │
│  - Generates candidate model architectures                   │
│  - Uses cost model to rank candidates                       │
│  - Outputs: model config (channels, blocks, kernel sizes)   │
└──────────────────┬──────────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────────┐
│  Model Conversion                                            │
│  - Converts candidate to TFLM + ESP-DL runtimes             │
│  - Records model metadata (params, ops, binary size)        │
└──────────────────┬──────────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────────┐
│  Board Profiler (ESP32-S3)                                   │
│  - Measures: invoke_us, arena/heap, binary_size              │
│  - On-device accuracy validation                            │
└──────────────────┬──────────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────────┐
│  Cost Model Calibration                                      │
│  - Fits: latency ~ f(channels, blocks, kernel_sizes)         │
│  - Fits: memory ~ f(channels, blocks, ops)                  │
│  - Updates NAS ranking function                              │
└──────────────────┬──────────────────────────────────────────┘
                   │
                   ▼
              (loop back to NAS)
```

### 5.2 Cost Model Inputs

| Input | Source |
|-------|--------|
| `num_params` | Model definition |
| `estimated_peak_activation` | Model analysis (before board run) |
| `tflm_invoke_us` | Board measurement |
| `espdl_invoke_us` | Board measurement |
| `tflm_min_arena` | Board measurement |
| `binary_size` | Board measurement |
| `accuracy` | On-device validation |

### 5.3 Cost Model Form

A simple linear combination:

```
cost = w_latency * invoke_us
     + w_memory * (arena + activation)
     + w_binary * binary_size
     + w_error_penalty * (1 - accuracy)
```

Weights `w_*` are calibrated from characterization data.

---

## 6. Characterization Data Schema

### 6.1 Fields

| Field | Type | Description |
|-------|------|-------------|
| `model_id` | string | Unique identifier, e.g. `dscnn_h64_k7_b2` |
| `architecture` | string | CNN1D or DS-CNN |
| `variant` | string | Variant name, e.g. `baseline`, `tiny`, `large` |
| `input_shape` | list[int] | e.g. `[1, 512, 9]` |
| `num_classes` | int | Number of output classes |
| `dtype` | string | `float32`, `int8`, `uint8` |
| `quantization` | string | `none`, `dynamic`, `post-training` |
| `params` | int | Total parameter count |
| `tflite_size` | float | TFLite flatbuffer (KB) |
| `espdl_size` | float | ESP-DL model file (KB) |
| `c_array_size` | float | C array representation (KB) |
| `binary_size` | float | Firmware binary increment (KB) |
| `op_list` | list[str] | TFLM ops used |
| `largest_tensor` | int | Largest intermediate tensor (bytes) |
| `estimated_peak_activation` | int | Estimated peak activation memory (bytes) |
| `tflm_min_arena` | int | Minimum TFLM arena (bytes) |
| `tflm_allocate_success` | bool | Whether allocation succeeded |
| `tflm_invoke_us` | float | TFLM invoke time (us) |
| `espdl_internal_ram` | int | ESP-DL internal RAM (bytes) |
| `espdl_psram` | int | ESP-DL PSRAM (bytes) |
| `espdl_invoke_us` | float | ESP-DL invoke time (us) |
| `free_heap` | int | Free heap before inference (bytes) |
| `psram_used` | int | PSRAM allocated before inference (bytes) |
| `protocol_bytes` | int | Protocol message bytes per window |
| `accuracy` | float | Classification accuracy (0-1) |
| `macro_f1` | float | Macro F1 score (0-1) |
| `notes` | string | Free-form notes |

### 6.2 CSV Format

All fields are written as a header row in `model_profile_schema.csv`. Null values are represented as empty strings.

---

## 7. Implementation

See:
- `swarm_sense/analysis/model_profile_schema.py` — CSV schema management
- `swarm_sense/analysis/profile_table.py` — High-level profile table interface
- `docs/planning/templates/model_profile_schema.csv` — Template CSV file

---

## 8. Measurement Protocol

### 8.1 TFLM Measurement

```python
# Pseudocode for TFLM measurement
import tflite
import numpy as np

resolver = tflite.MicroMutableOpResolver(...)
resolver.AddAll()
arena_size = 1024 * 1024  # 1MB starting point

model = tflite.FlatBufferModel.BuildFromFile(tflite_path)
interpreter = tflite.Interpreter(model, resolver, arena_size, allocator)
interpreter.AllocateTensors()

# Measure allocation
before_alloc = get_heap_free()
interpreter.AllocateTensors()
after_alloc = get_heap_free()
arena_used = before_alloc - after_alloc

# Measure invoke
start = esp_timer_get_time_us()
interpreter.Invoke()
end = esp_timer_get_time_us()
invoke_us = end - start
```

### 8.2 ESP-DL Measurement

```c
// Pseudocode for ESP-DL measurement
uint64_t start = esp_timer_get_time_us();
esp_dl_model_run(model, input, output);
uint64_t end = esp_timer_get_time_us();

int internal_ram = esp_dl_get_internal_ram_usage(model);
int psram = esp_dl_get_psram_usage(model);
```

---

## 9. Notes

- All measurements are **server-side only** — no real ESP32-S3 board required for schema definition
- Board profiling is deferred to Phase 4.4 (board bring-up)
- This schema is intentionally flat and CSV-friendly for easy analysis
- Pandas is optional; the schema module works with plain Python lists and dicts

---

*Document created by scheduler-characterization-agent for Phase 4.3*

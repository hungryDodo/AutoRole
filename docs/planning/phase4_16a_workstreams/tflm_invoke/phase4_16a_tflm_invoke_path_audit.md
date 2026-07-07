# Phase 4.16a TFLM Invoke Path Audit

**Date:** 2026-05-03
**Agent:** Subagent B (TFLM-Invoke-Path-Agent)
**Repo:** /home/appuser/projects/AutoRole

---

## Summary

The firmware has **two distinct model components** with different TFLM invoke paths:

| Component | Classification | Notes |
|-----------|---------------|-------|
| `swarmsense_model_profiler` | **REAL_TFLM** | Full MicroInterpreter + AllocateTensors + Invoke, conditional on `CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM` |
| `swarmsense_model` (stub) | **STUB** | Returns synthetic rotating label results, no TFLM |
| `autorole_model` | **STUB** | SKELETON - returns zero output, Flash read not implemented |
| `app_main` | **SYNTHETIC_ONLY** | Phase 3.5 pipeline smoke test, uses `swarmsense_model` stub |
| `swarmsense_transport` | **STUB** | ESP-NOW, UDP, BLE all stubbed to ESP_ERR_NOT_SUPPORTED |

---

## Component-by-Component Analysis

### 1. `swarmsense_model_profiler` — **REAL_TFLM**

**Files:**
- `/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler.cpp`
- `/firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt`

**TFLM Stack Found:**
```cpp
static tflite::MicroInterpreter* s_interpreter = NULL;
static TfLiteTensor* s_input = NULL;
static TfLiteTensor* s_output = NULL;
static const tflite::Model* s_model = NULL;

// GetModel
s_model = tflite::GetModel(model_data);

// MicroMutableOpResolver<20> with AddFullyConnected, AddConv2D, etc.

// MicroInterpreter construction
static tflite::MicroInterpreter static_interpreter(s_model, resolver, s_tensor_arena, s_arena_bytes);

// AllocateTensors
TfLiteStatus allocate_status = s_interpreter->AllocateTensors();

// Invoke
TfLiteStatus invoke_status = s_interpreter->Invoke();
```

**Build Configuration:**
- `sdkconfig.defaults`: `CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y`, `CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES=65536`
- `CMakeLists.txt`: requires `esp-tflite-micro` component
- Supports multiple models via `-DAUTOROE_MODEL_PROFILER_MODEL=<model>`: `DSCNN_V2_TINY_INT8`, `DSCNN_V2_SMALL_INT8`, `CNN1D_TINY_INT8`, etc.

**Real Invoke Logs (when TFLM enabled):**
```
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_INIT_OK input_bytes=... output_bytes=...
MODEL_PROFILER_RESULT invoke_us=... arena_bytes=65536 free_heap_before=... free_heap_after=... min_free_heap=... label=N confidence_q=... margin_q=...
```

---

### 2. `swarmsense_model` (stub component) — **STUB**

**File:** `/firmware/esp32s3_swarmsense/components/swarmsense_model/swarmsense_model_stub.c`

```c
int swarmsense_model_infer(...) {
    result->predicted_label = s_seq % 6;     // rotates 0-5
    result->confidence_q = 800;             // fixed ~0.78
    result->margin_q = 512;                  // fixed ~0.50
    result->num_classes = 6;
}
```

**No TFLM references.** Returns deterministic synthetic output.

---

### 3. `autorole_model` — **STUB (SKELETON)**

**File:** `/firmware/esp32s3_swarmsense/main/autorole_model.c`

```c
esp_err_t model_infer(...) {
    // TODO: Actually run inference through the loaded model
    memset(output, 0, output_size);  // Placeholder: zero output
    return ESP_OK;
}
```

**No TFLM references.** Flash partition read is TODO. Returns zero output.

---

### 4. `app_main` — **SYNTHETIC_ONLY (Phase 3.5 pipeline smoke test)**

**File:** `/firmware/esp32s3_swarmsense/main/app_main.c`

This is a **pipeline smoke test** that exercises:
1. `swarmsense_model_init` (stub)
2. `swarmsense_transport_init` (stub)
3. `swarmsense_model_infer` (stub)
4. `swarmsense_encode_msg` / `swarmsense_decode_msg`
5. `swarmsense_transport_send/recv` (stub)
6. `swarmsense_select_specialist`
7. `swarmsense_transport_get_stats`

Uses hardcoded `s_node_msgs[3]` with synthetic expected values. Not real TFLM.

---

### 5. `swarmsense_transport` — **STUB**

**File:** `/firmware/esp32s3_swarmsense/main/swarmsense_transport.c`

All backends stubbed:
- **ESP-NOW:** `transport_send_gossip` just updates stats, `transport_recv_gossip` always returns `ESP_ERR_TIMEOUT`
- **UDP:** Returns `ESP_ERR_NOT_SUPPORTED`
- **BLE:** Returns `ESP_ERR_NOT_SUPPORTED`

---

## Build Configuration

### Windows Build Command (Real TFLM)

```powershell
# From firmware/esp32s3_swarmsense/
idf.py build
```

The `sdkconfig.defaults` sets:
```
CONFIG_AUTOROE_MODEL_PROFILER_ENABLE=y
CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y
CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES=65536
CONFIG_AUTOROE_MODEL_PROFILER_MODEL="DSCNN_V2_TINY_INT8"
```

To override model selection:
```powershell
idf.py -DAUTOROE_MODEL_PROFILER_MODEL=DSCNN_V2_SMALL_INT8 build
```

---

## Key Findings

1. **Only `swarmsense_model_profiler` has real TFLM invoke path.** It uses `MicroInterpreter`, `AllocateTensors`, and `Invoke()` when `CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y`.

2. **`autorole_model` is a skeleton stub.** Does not call TFLM. Flash partition read is unimplemented.

3. **`app_main` is a Phase 3.5 synthetic smoke test.** Does not exercise real TFLM.

4. **Transport layer is fully stubbed.** ESP-NOW send/receive are stubs.

5. **Model data files exist** in `model_data/dscnn_v2_tiny_int8/`, etc., containing `model_data.cc` and `model_data.h`.

---

## Test Results

```
tests/test_phase4_16a_tflm_invoke_path.py - 8 passed

test_autorole_model_has_real_tflm         -> STUB (no TFLM API)
test_app_main_has_invoke                  -> SYNTHETIC_ONLY (uses stub model)
test_swarmsense_model_component           -> STUB (synthetic rotating labels)
test_model_profiler_has_real_tflm         -> REAL_TFLM (full TFLM stack)
test_cmake_enables_tflm                   -> esp-tflite-micro required, model_data.cc built
test_sdkconfig_enables_tflm               -> CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y
test_transport_is_stub                    -> ESP-NOW/UDP/BLE all stubbed
test_model_data_files_exist               -> model_data dirs found
```
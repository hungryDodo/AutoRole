# Phase 4.3: TFLM Memory Recording Plan

**Date**: 2026/05/02
**Status**: Planning document — firmware changes pending

## 1. Background

Phase 4.2c board measurements showed:
- DS-CNN v2 small blocked at tensor_alloc_failed for all arena sizes (64KB, 128KB, 192KB)
- CNN1D small succeeds with 64 KB arena, 86.6 ms inference
- The blocking is the **peak tensor size** (294 KB), not arena configuration

Precise arena measurement requires either:
1. RecordingMicroAllocator / RecordingMicroInterpreter (espressif/esp-tflite-micro)
2. Arena binary search (doubling arena until AllocateTensors succeeds)
3. ESP-IDF heap tracing integration

---

## 2. RecordingMicroAllocator / RecordingMicroInterpreter

### 2.1 Availability Check

The espressif/esp-tflite-micro v1.3.5 component was cloned in Phase 4.1. Checking availability:

**RecordingMicroAllocator** — exists in `tensorflow/lite/micro/micro_allocator.h`:
```cpp
// TFLM v1.3.5 — tensorflow/lite/micro/micro_allocator.h
class RecordingMicroAllocator : public MicroAllocator {
    // Records all allocation requests with backtrace/size information
};
```

**RecordingMicroInterpreter** — exists in `tensorflow/lite/micro/micro_interpreter.h`:
```cpp
// TFLM v1.3.5 — tensorflow/lite/micro/micro_interpreter.h
class RecordingMicroInterpreter : public MicroInterpreter {
    // Records arena usage statistics
};
```

Both are available in the current TFLM version.

### 2.2 Kconfig Integration

Enable recording allocator via Kconfig:

```kconfig
# In swarmsense_model_profiler/Kconfig.projbuild
config AUTOROE_MODEL_PROFILER_RECORDING_ALLOCATOR
    bool "Enable recording allocator for arena profiling"
    default n
    depends on AUTOROE_MODEL_PROFILER_USE_TFLM
    help
        Enable RecordingMicroAllocator to record all tensor allocation requests.
        Outputs detailed arena usage for memory debugging.

config AUTOROE_MODEL_PROFILER_HEAP_TRACE
    bool "Enable ESP-IDF heap tracing during profiling"
    default n
    depends on AUTOROE_MODEL_PROFILER_USE_TFLM
    help
        Enable ESP-IDF heap tracing to capture heap allocation deltas.
```

### 2.3 Implementation (when enabled)

```cpp
#include "tensorflow/lite/micro/recording_micro_allocator.h"
#include "tensorflow/lite/micro/recording_micro_interpreter.h"

// Replace MicroInterpreter with RecordingMicroInterpreter
static RecordingMicroInterpreter static_interpreter(
    s_model, resolver, s_tensor_arena, s_arena_bytes,
    RecordingMicroAllocator::GetRecordedAllocations());

// After inference:
auto* allocator = static_interpreter.GetMicroAllocator();
auto& recordings = allocator->GetRecordings();
printf("RECORDING_ARENA total_allocated=%zu peak=%zu\n",
       recordings.total_allocated, recordings.peak);
// Also log per-tensor details
```

---

## 3. Arena Binary Search (Fallback)

If RecordingMicroAllocator is not available or disabled, binary search provides a fallback:

### 3.1 Algorithm

```
Start: arena = 4096 (4 KB)
While arena <= MAX_ARENA:
    Allocate arena from heap (MALLOC_CAP_8BIT)
    Initialize TFLM interpreter with arena
    If AllocateTensors() succeeds:
        Record arena as SUCCESS
        Break (found minimum viable)
    Else:
        Record arena as FAIL
        Free arena
        arena *= 2  (double)
Final: tflm_min_arena = minimum successful arena size
```

### 3.2 Implementation

```cpp
uint32_t find_min_arena(void) {
    static const uint32_t MAX_SEARCH_ARENA = 196608;  // 192 KB
    
    for (uint32_t arena = 4096; arena <= MAX_SEARCH_ARENA; arena *= 2) {
        uint8_t* test_arena = (uint8_t*)heap_caps_malloc(arena, MALLOC_CAP_8BIT);
        if (!test_arena) {
            printf("BINARY_SEARCH arena=%lu MALLOC_FAILED\n", (unsigned long)arena);
            continue;
        }
        
        // Try to initialize and allocate tensors
        tflite::MicroInterpreter test_interpreter(s_model, resolver, test_arena, arena);
        TfLiteStatus status = test_interpreter.AllocateTensors();
        
        if (status == kTfLiteOk) {
            printf("BINARY_SEARCH SUCCESS arena=%lu\n", (unsigned long)arena);
            free(test_arena);
            return arena;  // Found minimum
        }
        
        printf("BINARY_SEARCH FAIL arena=%lu\n", (unsigned long)arena);
        free(test_arena);
    }
    
    return 0;  // Failed to find viable arena
}
```

### 3.3 Notes

- Binary search is O(log n) — only ~6 iterations from 4 KB to 192 KB
- Destructive: re-initializes model multiple times
- Useful for one-time profiling, not runtime adaptation
- Does not require RecordingMicroAllocator

---

## 4. ESP-IDF Heap Tracing Integration

### 4.1 Available APIs

ESP-IDF v6.0 provides heap tracing:

```c
#include "esp_heap_trace.h"

// Initialize heap trace (single-shot mode)
esp_heap_trace_init();

// Configure to trace specific memory caps
heap_trace_start(HEAP_TRACE_ALL);

// After inference:
heap_trace_stop();
heap_trace_dump();
```

Key functions:
- `esp_heap_trace_alloc_get_count()` — number of recorded allocations
- `esp_heap_trace_dump()` — print all allocation records with address/size/backtrace
- `heap_trace_start(HEAP_TRACE_ALL)` — start tracing all allocations
- `heap_trace_stop()` — stop tracing

### 4.2 Integration Points

The profiler already tracks heap deltas via `heap_caps_get_free_size()`. The gap is precise **per-tensor** allocation tracking.

Two approaches:

**Approach A — Wrap AllocateTensors() with heap trace:**
```cpp
heap_trace_start(HEAP_TRACE_ALL);
TfLiteStatus status = s_interpreter->AllocateTensors();
heap_trace_stop();

// Post-allocate dump:
heap_trace_dump();  // Prints all allocations since start
```

**Approach B — Custom allocation wrapper:**
```cpp
// Replace heap_caps_malloc with traced version
static void* traced_alloc(size_t size, const char* tag) {
    void* ptr = heap_caps_malloc(size, MALLOC_CAP_8BIT);
    printf("HEAP_ALLOC tag=%s size=%zu ptr=%p\n", tag, size, ptr);
    return ptr;
}
```

### 4.3 Kconfig Options

```kconfig
config AUTOROE_MODEL_PROFILER_HEAP_TRACE_MODE
    bool "Enable heap tracing"
    default n
    depends on AUTOROE_MODEL_PROFILER_USE_TFLM
    help
        Enable ESP-IDF heap tracing for allocation analysis.

menu "Heap Tracing Options"
    config AUTOROE_MODEL_PROFILER_HEAP_TRACE_BEFORE
        bool "Trace before AllocateTensors"
        default y
        depends on AUTOROE_MODEL_PROFILER_HEAP_TRACE_MODE
    
    config AUTOROE_MODEL_PROFILER_HEAP_TRACE_AFTER
        bool "Trace after AllocateTensors"
        default y
        depends on AUTOROE_MODEL_PROFILER_HEAP_TRACE_MODE
endmenu
```

---

## 5. PSRAM vs Internal DRAM Allocation

### 5.1 Memory Cap APIs

ESP32-S3 has 8 MB PSRAM available. TFLM can use PSRAM for tensor arena:

```cpp
// Allocate tensor arena in PSRAM instead of internal DRAM
s_tensor_arena = (uint8_t*)heap_caps_malloc(
    s_arena_bytes,
    MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);  // PSRAM with DMA capability
```

### 5.2 Measuring PSRAM vs Internal

```cpp
// Internal DRAM free
uint32_t internal_free = heap_caps_get_free_size(MALLOC_CAP_8BIT);

// PSRAM free
uint32_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);

// Combined
uint32_t total_free = heap_caps_get_free_size(MALLOC_CAP_8BIT | MALLOC_CAP_SPIRAM);

printf("MEMORY internal_free=%lu psram_free=%lu\n",
       (unsigned long)internal_free,
       (unsigned long)psram_free);
```

### 5.3 PSRAM Tensor Arena Strategy

If internal DRAM is insufficient for a model, PSRAM can be used:

```cpp
#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_PSRAM_ARENA
    // Allocate arena in PSRAM
    s_tensor_arena = (uint8_t*)heap_caps_malloc(
        s_arena_bytes,
        MALLOC_CAP_SPIRAM);
    
    printf("MODEL_PROFILER_INIT PSRAM arena=%lu\n", (unsigned long)s_arena_bytes);
#else
    // Allocate arena in internal DRAM
    s_tensor_arena = (uint8_t*)heap_caps_malloc(
        s_arena_bytes,
        MALLOC_CAP_8BIT);
#endif
```

Kconfig option:
```kconfig
config AUTOROE_MODEL_PROFILER_USE_PSRAM_ARENA
    bool "Allocate tensor arena in PSRAM"
    default n
    depends on AUTOROE_MODEL_PROFILER_USE_TFLM
    help
        Use PSRAM instead of internal DRAM for TFLM tensor arena.
        Allows larger models but with higher latency.
```

---

## 6. Implementation Roadmap

### Phase 4.3a — Arena Binary Search (Immediate)

Minimal firmware change, no RecordingMicroAllocator dependency:

1. Add `find_min_arena()` function in `swarmsense_model_profiler.cpp`
2. Add `AUTOROE_MODEL_PROFILER_BINARY_SEARCH` Kconfig bool
3. Add monitor command `PROFILER_BINARY_SEARCH` to trigger search
4. Run on CNN1D small to verify 64 KB minimum

**Estimated firmware changes**: ~50 lines in profiler, ~5 lines Kconfig

### Phase 4.3b — Recording Micro Allocator (Next)

1. Add `AUTOROE_MODEL_PROFILER_RECORDING_ALLOCATOR` Kconfig
2. Replace `MicroInterpreter` with `RecordingMicroInterpreter` when enabled
3. Output arena usage statistics after inference
4. Test on DS-CNN v2 small with int8 variant

**Estimated firmware changes**: ~30 lines in profiler, ~10 lines Kconfig

### Phase 4.3c — PSRAM Arena Support (If Needed)

1. Add `AUTOROE_MODEL_PROFILER_USE_PSRAM_ARENA` Kconfig
2. Modify `swarmsense_model_profiler_init()` to use PSRAM cap when enabled
3. Test DS-CNN v2 small with PSRAM arena

**Estimated firmware changes**: ~20 lines in profiler, ~5 lines Kconfig

---

## 7. Firmware Changes Required

### 7.1 swarmsense_model_profiler.cpp

```cpp
// Changes needed:

// 1. Add find_min_arena() function
uint32_t find_min_arena(const tflite::Model* model, 
                        tflite::MicroMutableOpResolver& resolver) {
    // Binary search starting at 4KB, doubling until AllocateTensors succeeds
}

// 2. Add PROFILER_BINARY_SEARCH monitor command
//    Triggered via UART/console

// 3. Add RecordingMicroInterpreter path
#ifdef CONFIG_AUTOROE_MODEL_PROFILER_RECORDING_ALLOCATOR
    static RecordingMicroInterpreter static_interpreter(...);
    // Post-inference: dump recording statistics
#else
    static MicroInterpreter static_interpreter(...);
#endif

// 4. Add PSRAM arena allocation path
#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_PSRAM_ARENA
    s_tensor_arena = heap_caps_malloc(s_arena_bytes, MALLOC_CAP_SPIRAM);
#else
    s_tensor_arena = heap_caps_malloc(s_arena_bytes, MALLOC_CAP_8BIT);
#endif
```

### 7.2 swarmsense_model_profiler/Kconfig.projbuild

```kconfig
// Add after AUTOROE_MODEL_PROFILER_ARENA_BYTES:

config AUTOROE_MODEL_PROFILER_BINARY_SEARCH
    bool "Enable arena binary search"
    default n
    depends on AUTOROE_MODEL_PROFILER_USE_TFLM

config AUTOROE_MODEL_PROFILER_RECORDING_ALLOCATOR
    bool "Enable recording allocator for arena profiling"
    default n
    depends on AUTOROE_MODEL_PROFILER_USE_TFLM

config AUTOROE_MODEL_PROFILER_USE_PSRAM_ARENA
    bool "Allocate tensor arena in PSRAM"
    default n
    depends on AUTOROE_MODEL_PROFILER_USE_TFLM
```

### 7.3 swarmsense_profiler/CMakeLists.txt

```cmake
# Heap tracing dependency
idf_component_register(REQUIRES log esp_timer esp_driver_gpio esp_heap_trace)
```

---

## 8. Summary

| Approach | Complexity | Precision | Firmware Change |
|----------|------------|-----------|-----------------|
| Arena binary search | Low | Arena minimum | ~50 lines |
| RecordingMicroAllocator | Medium | Per-tensor peak | ~40 lines |
| ESP-IDF heap tracing | Medium | Per-allocation trace | ~30 lines |
| PSRAM arena | Low | External RAM | ~25 lines |

**Recommended order**:
1. Arena binary search (immediate, minimal risk)
2. RecordingMicroAllocator (when precision needed)
3. PSRAM arena (only if internal DRAM truly insufficient after int8)

**Key constraint**: DS-CNN v2 and MLP are blocked at peak tensor level (294 KB > 284 KB DRAM), not at arena level. Arena tuning cannot solve this — only int8 quantization, model architecture changes, or PSRAM relocation will help.

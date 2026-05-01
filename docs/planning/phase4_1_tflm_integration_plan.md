# Phase 4.1 Plan: TFLM Integration + ESP32-S3 Board Profiling

Date: 2026-05-01

## Goal

Integrate TFLite Micro (TFLM) into the ESP-IDF firmware and run real inference latency/arena/heap profiling on ESP32-S3 hardware.

## Pre-conditions

1. `.tflite` flatbuffer models already exported (Phase 4.0)
2. C arrays already generated at `artifacts/phase4_0/c_arrays/<model>/`
3. `swarmsense_model_profiler` stub component exists in firmware
4. Two ESP32-S3 boards available (sender + receiver)
5. Windows environment for flashing (ESP-IDF + esptool)

## Architecture Decision: Use MLP First

**Rationale**: MLP is the largest model (299,808 B flatbuffer, 74K params) and represents the worst-case arena/load time. Starting with the largest model gives an upper bound. If MLP works, smaller models will too.

DS-CNN is minimal (28 params, 3.8KB) — too small to be interesting for profiling.

## Step 1: Design a Realistic DS-CNN (Architecture Fix)

Before profiling, design a proper DS-CNN for Phase 2 DS-CNN research:

```
Input: (128, 9) → reshape to (128, 9, 1)
DWConv2D: kernel=3x3, depth_multiplier=1 → (128, 9, 1)
BN → ReLU
PointConv2D: filters=32, kernel=1x1 → (128, 9, 32)
DWConv2D: kernel=3x3, depth_multiplier=1 → (128, 9, 32)
BN → ReLU
PointConv2D: filters=64, kernel=1x1 → (128, 9, 64)
Global Average Pooling → (64)
Dense(num_classes=8) → softmax
```

Expected params: ~10-15K. Target flatbuffer: ~50-80KB.

**Action**: Add complete DS-CNN to `model_defs.py` as `build_dscnn_v2()` and re-export.

## Step 2: Firmware TFLM Integration

### 2.1 Add esp-tflite-micro component

In `firmware/esp32s3_swarmsense/`:

```bash
idf.py add-dependency esp-tflite-micro
```

Or manually add to `main/CMakeLists.txt` and `sdkconfig`.

### 2.2 Connect C arrays to model_profiler

Copy selected C array to `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data.cc`:

```bash
cp artifacts/phase4_0/c_arrays/mlp_random/model_data.cc \
   firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data.cc
cp artifacts/phase4_0/c_arrays/mlp_random/model_data.h \
   firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data.h
```

### 2.3 Replace stub with TFLM implementation

Replace `swarmsense_model_profiler_stub.c` with actual TFLM code:

```c
#include "swarmsense_model_profiler.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"

static tflite::MicroInterpreter* interpreter = NULL;
static TfLiteTensor* input_tensor = NULL;
static TfLiteTensor* output_tensor = NULL;

model_profiler_t* model_profiler_init(void) {
    tflite::InitializeTarget();
    // Allocate arena
    static uint8_t tensor_arena[128 * 1024];  // 128KB — tune this
    return (model_profiler_t*)tensor_arena;
}

int model_profiler_load_model(model_profiler_t* profiler,
                              const uint8_t* model_data,
                              size_t model_size) {
    // Build model from flatbuffer
    // Initialize op resolver
    // Create interpreter
    // Allocate tensors
    return 0;
}
```

### 2.4 Add esp_timer instrumentation

In `model_profiler_invoke()`:

```c
int model_profiler_invoke(...) {
    int64_t start = esp_timer_get_time_us();

    TfLiteStatus status = interpreter->Invoke();

    int64_t end = esp_timer_get_time_us();
    last_invoke_us_ = end - start;

    // Extract output tensor → label/confidence/margin
    return status == kTfLiteOk ? 0 : -1;
}
```

## Step 3: Memory Configuration

### Arena sizing

| Model | Arena Needed |
|-------|-------------|
| CNN1D (19KB) | ~32-64KB |
| MLP (299KB) | ~128-256KB |
| DS-CNN v2 (~60KB) | ~64-96KB |

Start conservative (256KB) and shrink if heap is tight.

### Heap watermark

After `model_profiler_init()`, record `heap_caps_get_free_size(MALLOC_CAP_INTERNAL)` as baseline.

After `model_profiler_load_model()`, record again — difference = arena allocated.

## Step 4: Build and Flash

```powershell
# Build
idf.py -B build_profiler build

# Flash both boards
.\scripts\flash_node.ps1 -Role SENDER -Port COM8
.\scripts\flash_node.ps1 -Role RECEIVER -Port COM11

# Monitor
idf.py -p COM8 monitor
idf.py -p COM11 monitor
```

## Step 5: Run Profiling and Parse

Profile scripts from Phase 3.9 (`run_multirate_profile.ps1`) can be adapted for model profiling output.

Expected CSV columns:
- `model_name`
- `invoke_us` (microseconds)
- `tensor_arena_bytes`
- `heap_free_before`
- `heap_free_after`
- `predicted_label`
- `confidence`
- `margin`

## Risks and Mitigations

| Risk | Mitigation |
|------|-----------|
| Arena too small → OOM | Start with 256KB, print actual usage, increase if needed |
| Unsupported TFLM ops in DS-CNN | Use MLP first; if MLP works, DS-CNN likely fine |
| Int8 quantization accuracy | Start with float32; add int8 in Phase 4.2 if time allows |
| Stack overflow | Increase task stack in sdkconfig |
| Binary size too large | Use MLP (300KB) as upper bound; DS-CNN ~60KB |
| Build time too long | Use idf.py build remotely if local is slow |

## Dependencies

- ESP-IDF v6.0.1 with esp-tflite-micro component
- esp_timer (for microsecond-accurate timing)
- heap_caps (for memory tracking)
- Two ESP32-S3 DevKitC boards
- Working ESP-NOW (from Phase 3.6-3.9)
- CSV log parser (from Phase 3.7)

## Success Criteria

1. `model_profiler_load_model()` returns 0 (model loads successfully)
2. `model_profiler_invoke()` returns 0 and produces label/confidence/margin
3. `model_profiler_last_invoke_us()` reports > 0 microseconds
4. Tensor arena size recorded
5. Heap watermark recorded
6. CSV output parsed into summary table

## Timeline

- Step 1 (DS-CNN v2 design): 1 hour
- Step 2 (TFLM integration): 2-4 hours
- Step 3 (memory config): 1 hour
- Step 4 (build/flash): 1 hour
- Step 5 (run/parse): 1 hour
- **Total**: ~6-8 hours

## Parallelization Opportunity

While waiting for board flashing, could:
- Run DS-CNN v2 re-export on server
- Generate int8 quantized version of MLP (with synthetic representative data)
- Write board-side CSV parser for model profiling output
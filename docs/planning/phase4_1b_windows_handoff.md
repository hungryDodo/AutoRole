# Phase 4.1b: Windows Profiler Component Handoff

## Created: 2026/05/02

## What Was Done

Created the full `swarmsense_model_profiler` component skeleton from scratch, following the pattern established by `swarmsense_model`.

### Directory Structure

```
firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/
  CMakeLists.txt
  Kconfig.projbuild
  swarmsense_model_profiler.c
  include/swarmsense_model_profiler.h
  model_data/
    CMakeLists.txt
    model_data.cc
    include/model_data.h
    metadata.json
```

### Key Files

| File | Purpose |
|------|---------|
| `swarmsense_model_profiler.h` | Public API: `profiler_init`, `profiler_invoke`, `profiler_log_result`, `MODEL_PROFILER_*` macros |
| `swarmsense_model_profiler.c` | Stub implementation (synthetic results + fake timing) |
| `model_data.cc` | Minimal FlatBuffer stub (valid magic bytes only) |
| `model_data.h` | Extern declarations for `g_dscnn_v2_model_data[]`, `g_dscnn_v2_model_size` |
| `metadata.json` | Model metadata: 128 window, 9 channels, 6 classes |
| `Kconfig.projbuild` | `AUTOROE_MODEL_PROFILER_ENABLE`, `AUTOROE_MODEL_PROFILER_USE_TFLM`, `AUTOROE_MODEL_PROFILER_ARENA_BYTES` |
| `CMakeLists.txt` | Component registration |

### API (from `swarmsense_model_profiler.h`)

```c
// Macros (no-op when disabled)
MODEL_PROFILER_INIT();
MODEL_PROFILER_INVOKE(window, window_size, in_channels, result);
MODEL_PROFILER_RESULT("label", result);

// Functions
int swarmsense_model_profiler_init(void);
int swarmsense_model_profiler_invoke(const float*, int, int, profiler_result_t*);
void swarmsense_model_profiler_log_result(const char*, const profiler_result_t*);
void swarmsense_model_profiler_get_metadata(uint8_t*, int*, int*);
```

### Profiler Result Struct

```c
typedef struct {
    uint8_t  predicted_label;
    int16_t  confidence_q;      // Q10 fixed point
    int16_t  margin_q;         // Q10 fixed point
    uint32_t inference_time_us;
    uint32_t arena_used_bytes;
} profiler_result_t;
```

### Kconfig Options

| Symbol | Type | Default | Depends |
|--------|------|---------|---------|
| `AUTOROE_MODEL_PROFILER_ENABLE` | bool | n | - |
| `AUTOROE_MODEL_PROFILER_USE_TFLM` | bool | n | `ENABLE` |
| `AUTOROE_MODEL_PROFILER_ARENA_BYTES` | int | 4096 | `USE_TFLM` |

### Stub Behavior

When `ENABLE=y` but `USE_TFLM=n`:
- `init`: prints "Profiler init: stub mode"
- `infer`: rotates through labels 0-5, confidence=800, margin=512, fake ~50us timing
- `log_result`: prints all fields via ESP_LOGI

### TODO for Phase 4.2

1. Add `esp-tflite-micro` to component dependencies
2. Replace stub `model_data.cc` with real compiled FlatBuffer
3. Implement TFLM init/invoke in `swarmsense_model_profiler.c`
4. Set `CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y` and build

### Build Status

- Stub build: NOT YET TESTED (component not yet added to main/CMakeLists.txt)
- Need to add `swarmsense_model_profiler` to main `REQUIRES` list in `main/CMakeLists.txt`

## Files Created

1. `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt`
2. `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/Kconfig.projbuild`
3. `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler.c`
4. `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/include/swarmsense_model_profiler.h`
5. `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/CMakeLists.txt`
6. `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/model_data.cc`
7. `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/include/model_data.h`
8. `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/metadata.json`
9. `docs/planning/phase4_2_windows_model_profiler_runbook.md`
10. `docs/planning/phase4_1b_windows_handoff.md`
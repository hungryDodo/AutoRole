# Phase 4.1 TFLM Dependency Audit

**Date:** 2026-05-01
**Purpose:** TFLM/esp-tflite-micro dependency integration strategy for ESP-IDF firmware

---

## 1. Component Structure Investigation

### esp-tflite-micro

- **Repository:** https://github.com/espressif/esp-tflite-micro
- **Type:** ESP-IDF managed component (esp-tflite-micro on ESP Component Registry)
- **TFLM version:** Synced from upstream tensorflow/tflite-micro
- **ESP-NN:** Integrated within this repo (compiled as part of every example) -- NOT a separate external dependency

**What esp-tflite-micro provides:**

| Path | Contents |
|------|----------|
| `tensorflow/lite/micro/micro_mutable_op_resolver.h` | Op resolver for registering kernels |
| `tensorflow/lite/micro/micro_interpreter.h` | TFLM interpreter (invoke model) |
| `tensorflow/lite/micro/micro_error_reporter.h` | Logging/error reporting |
| `tensorflow/lite/micro/arena_based_allocator.h` | Arena-based memory allocator |
| `tensorflow/lite/micro/system_setup.h` | Target initialization (`tflite::InitializeTarget()`) |
| `tensorflow/lite/schema/schema_generated.h` | FlatBuffer schema |
| `esp-nn/` | ESP-NN optimized kernels for ESP32 (conv, depthwise conv, fully-connected, pooling, softmax, activation) |

### esp-nn

- **Integrated into esp-tflite-micro** -- no separate fetch required
- Provides hardware-optimized kernels for ESP32-S3
- Used automatically when TFLM ops are resolved via `tflite::MicroMutableOpResolver`

### Minimal TFLM API Surface

The model profiler only needs these headers:

```c++
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"  // register ops
#include "tensorflow/lite/micro/micro_interpreter.h"          // run inference
#include "tensorflow/lite/micro/system_setup.h"               // InitializeTarget()
#include "tensorflow/lite/schema/schema_generated.h"          // model flatbuffer
```

---

## 2. Dependency Strategy Options

### Option A: idf.py Component Manager (Preferred)

**Add dependency:**
```powershell
cd firmware/esp32s3_swarmsense
idf.py add-dependency "esp-tflite-micro"
```

**What happens:**
1. `idf_component.yml` created in project root (git-track this)
2. `managed_components/esp-tflite-micro/` directory created (git-ignore this)
3. esp-nn automatically fetched as internal component of esp-tflite-micro

**idf_component.yml content:**
```yaml
dependencies:
  esp-tflite-micro:
```

**No separate esp-nn handling needed** -- esp-nn is embedded inside esp-tflite-micro.

**Git tracking:**
- Track: `idf_component.yml` (yes), `managed_components/` (no -- add to .gitignore)
- `.gitignore` entry: `managed_components/`

**Windows commands:**
```powershell
# Fetch dependency
idf.py add-dependency "esp-tflite-micro"

# Build
idf.py -B build_profiler build

# Flash and monitor
idf.py -p COM8 flash monitor
```

### Option B: Manual Fetch (Fallback)

If component manager fails (network issues, registry problems):

**Manual clone:**
```bash
cd firmware/esp32s3_swarmsense/components
git clone --depth 1 https://github.com/espressif/esp-tflite-micro.git
```

**Git tracking:**
- Track: `components/esp-tflite-micro/` (entire directory)
- Ignore: `components/esp-tflite-micro/tensorflow/lite/micro/examples/` (large, not needed)
- Or: use git submodule instead

**What files to track vs ignore in manual path:**

| Track | Ignore |
|-------|--------|
| All of esp-tflite-micro except examples/ | `esp-tflite-micro/examples/` (not needed for build) |
| `esp-tflite-micro/tensorflow/` | `esp-tflite-micro/.git/` |
| `esp-tflite-micro/esp-nn/` | `esp-tflite-micro/scripts/` (build tools) |
| `esp-tflite-micro/CMakeLists.txt` | `esp-tflite-micro/signal/` (signal processing demos) |

### Option C: Kconfig-Gated Dual Path (Stub/Real)

See Section 4 for Kconfig entries.

**Stub path:**
- `swarmsense_model_profiler_stub.c` compiles without any TFLM headers
- Stub returns synthetic results, does not require esp-tflite-micro
- Default: `CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=n` (stub mode)

**Real TFLM path:**
- Only compiled when `CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y`
- `swarmsense_model_profiler_tflm.c` conditionally includes TFLM headers
- Requires esp-tflite-micro component to be present

---

## 3. Build Integration

### CMakeLists.txt Update (swarmsense_model_profiler)

Current stub only requires `log` component. When TFLM enabled:

```cmake
idf_component_register(
    SRCS "swarmsense_model_profiler_stub.c"
    INCLUDE_DIRS "include"
    REQUIRES log
)

# Conditional TFLM block
if(CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM)
    target_compile_definitions(${COMPONENT_LIB} PUBLIC
        -DAUTOROE_USE_TFLM=1
        -DAUTOROE_TFLM_ARENA_BYTES=${CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES}
    )
    # Add TFLM source file when ready
    # target_sources(${COMPONENT_LIB} PRIVATE "swarmsense_model_profiler_tflm.c")
endif()
```

**Note:** Actual TFLM implementation file (`swarmsense_model_profiler_tflm.c`) not created yet -- Phase 4.2 territory. This audit only prepares the dependency wiring.

---

## 4. Kconfig Entries

Created at `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/Kconfig.projbuild`:

```
CONFIG_AUTOROE_MODEL_PROFILER_ENABLE          (bool, default y)       -- Enable component
CONFIG_AUTOROE_MODEL_PROFILER_STUB             (bool, default y)       -- Stub mode (no TFLM)
CONFIG_AUTOROE_MODEL_PROFILER_TFLM            (bool, default n)       -- Real TFLM mode
CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM        (bool, default n)       -- TFLM enable flag
CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES      (int,  default 65536)  -- Arena size (8KB-512KB)
CONFIG_AUTOROE_MODEL_PROFILER_MODEL_CNN1D      (bool, default y if TFLM, n if stub)
CONFIG_AUTOROE_MODEL_PROFILER_MODEL_MLP       (bool, default n)
CONFIG_AUTOROE_MODEL_PROFILER_MODEL_DSCNN_V2   (bool, default n)
CONFIG_AUTOROE_MODEL_PROFILER_SYNTHETIC_INPUT (bool, default y)
```

---

## 5. Files to Git-Track for TFLM Path

| File | Track? | Notes |
|------|--------|-------|
| `firmware/esp32s3_swarmsense/idf_component.yml` | YES | Created by idf.py add-dependency |
| `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/Kconfig.projbuild` | YES | Created in this phase |
| `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler_tflm.c` | YES | (Phase 4.2) TFLM implementation |
| `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data.cc` | YES | Model weights as C array (Phase 4.0) |
| `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data.h` | YES | Model header (Phase 4.0) |
| `firmware/esp32s3_swarmsense/.gitignore` | YES | Must add `managed_components/` |
| `firmware/esp32s3_swarmsense/managed_components/` | NO | Auto-created by idf.py, never commit |

---

## 6. What to Do If esp-tflite-micro Fetch Fails

**Step 1:** Check network connectivity and ESP Component Registry availability
```powershell
idf.py add-dependency "esp-tflite-micro" --verbose
```

**Step 2:** If registry unreachable, use manual fetch (Option B):
```bash
cd firmware/esp32s3_swarmsense/components
git clone --depth 1 https://github.com/espressif/esp-tflite-micro.git esp-tflite-micro
cd esp-tflite-micro
git submodule init
git submodule update
```

**Step 3:** Add to `main/CMakeLists.txt` via `components/` path instead of managed:
```cmake
# In main/CMakeLists.txt, add REQUIRES for esp-tflite-micro
idf_component_register(
    SRCS "app_main.c"
    INCLUDE_DIRS ""
    REQUIRES swarmsense_router swarmsense_protocol swarmsense_model swarmsense_transport swarmsense_status_led esp_timer esp_tflite_micro
)
```

**Step 4:** If still failing, fall back to stub mode (`CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=n`) -- no TFLM needed, profiler still builds and runs synthetic benchmarks.

---

## 7. Windows-Side Commands Summary

```powershell
# 1. Fetch esp-tflite-micro (creates idf_component.yml + managed_components/)
idf.py add-dependency "esp-tflite-micro"

# 2. Check it was fetched
dir managed_components\esp-tflite-micro

# 3. Enable TFLM mode in Kconfig
idf.py menuconfig
# Navigate to: Component config → Model Profiler Configuration
# Set: AUTOROE_MODEL_PROFILER_USE_TFLM = y
# Set: AUTOROE_MODEL_PROFILER_MODEL_CNN1D = y
# Save and exit

# 4. Build
idf.py -B build_profiler build

# 5. Flash
idf.py -p COM8 flash

# 6. Monitor
idf.py -p COM8 monitor
```

---

## 8. stub vs TFLM Dual Path Mechanism

The stub (`swarmsense_model_profiler_stub.c`) compiles cleanly with no TFLM headers.

When `CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y`, the build will require `managed_components/esp-tflite-micro/` to be present. If it's missing, cmake will fail with a "dependency not found" error for `esp_tflite_micro`.

The stub is **always compiled** (stub is the default). The real TFLM implementation (`swarmsense_model_profiler_tflm.c`) is conditionally added in Phase 4.2.

---

## 9. Notes

- **esp-idf idf.py is NOT available on this server** -- this document prepares files only; actual fetching happens on Windows
- **esp-nn is NOT a separate dependency** -- it is compiled within esp-tflite-micro automatically
- **idf_component.yml format** -- dependencies listed as `name: version` (or `name` for latest)
- **managed_components/ directory** -- created automatically by ESP-IDF component manager; must be in `.gitignore`
- **Phase 4.2** will add the actual `swarmsense_model_profiler_tflm.c` implementation with TFLM interpreter calls
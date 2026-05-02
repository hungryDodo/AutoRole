# Phase 4.4-v3b Firmware Build Audit

**Date:** 2026-05-02
**Branch:** swarmsense-har-mainline
**Agent:** firmware-build-agent (Phase 4.4-v3b)

---

## idf.py Status

- **idf.py NOT available on this server** (Linux server, no ESP-IDF installed)
- **ESP-IDF build must be verified on Windows** with ESP-IDF 5.x installed
- All checks below are structural/static analysis only — no actual compilation performed

---

## New Components Added in Phase 4.4-v3

### 1. autorole_model_store

**Path:** `firmware/esp32s3_swarmsense/components/autorole_model_store/`

| File | Status |
|------|--------|
| CMakeLists.txt | exists |
| Kconfig.projbuild | exists |
| Header: `include/autorole_model_store.h` | exists |
| Source: `autorole_model_store.c` | exists |

**Implementation:** STUB — uses in-memory mock model store instead of real FATFS/NVS. No actual Flash I/O. Suitable for smoke-test build verification but NOT for production.

**Dependency chain (REQUIRES in CMakeLists.txt):**
- `esp_partition` ✅
- `fatfs` ✅
- `nvs_flash` ✅

**Header include chain:** `autorole_model_store.h` includes only `<stdint.h>`, `<stddef.h>` — no chain to esp_timer or FATFS directly in the header. The `.c` file uses mock implementations, so no real Flash dependencies at build time.

---

### 2. swarmsense_protocol / role_protocol

**Path:** `firmware/esp32s3_swarmsense/components/swarmsense_protocol/`

| File | Status |
|------|--------|
| New header: `include/swarmsense_role_protocol.h` | exists |
| New source: `role_protocol.c` | exists |

**Implementation:** STUB — `role_encode_msg()` and `role_decode_msg()` both return `ROLE_ERR_NOT_IMPLEMENTED`. `role_auction_tick()` and `role_auction_select_winner()` also stub out. Will compile and link but protocol is non-functional.

**Header include chain:** `swarmsense_role_protocol.h` includes only `<stdint.h>`, `<stddef.h>` — clean chain, no ESP-IDF dependencies. Good for isolated build.

**Note:** The existing `swarmsense_protocol.h` / `swarmsense_protocol.c` (Phase 3.x ESPNOW encode/decode) is unchanged and separate from the new role protocol.

---

### 3. swarmsense_model / espdl_model

**Path:** `firmware/esp32s3_swarmsense/components/swarmsense_model/`

| File | Status |
|------|--------|
| `espdl_model.h` | NOT PRESENT |
| `espdl_model.c` | NOT PRESENT |
| `swarmsense_model.h` | exists |
| `swarmsense_model_stub.c` | exists (stub) |
| `model_data_int8/` directory | exists, but contains only `README.md` — no real int8 weights |

**Implementation:** STUB — `swarmsense_model_stub.c` returns synthetic inference results (rotating labels, fixed confidence/margin). No real TFLM integration.

**Naming note:** The task description references `espdl_model.h` and `espdl_model.c`, but the actual component has `swarmsense_model.h` and `swarmsense_model_stub.c`. The `espdl_model` naming does not appear in the codebase. This may indicate a naming mismatch between planned and implemented components.

**model_data_int8/ directory:** Only contains `README.md` — no `model_data.h`, no binary weights, no `cnn1d_int8_quantized.tflite` or `dscnn_v2_int8_quantized.tflite`. Future phase needs actual quantized model data.

---

### 4. swarmsense_transport (updated)

**Path:** `firmware/esp32s3_swarmsense/components/swarmsense_transport/`

| Feature | Status |
|---------|--------|
| Has backend selection API | YES — `swarmsense_transport.h` defines init/send/recv/poll API, no backend enum visible but structure allows mock backend |
| Has ESPNOW + UDP + BLE support stubs | PARTIAL — `swarmsense_transport_espnow.c` exists; `swarmsense_transport_udp.c` exists as stub; no BLE stub found |

**Files present:**
- `include/swarmsense_transport.h` ✅
- `swarmsense_transport.c` (mock ring buffer implementation) ✅
- `swarmsense_transport_espnow.c` (phase 3.6/3.7 real implementation) ✅
- `swarmsense_transport_udp/` directory with stub ✅
- No BLE transport found ❌

**Implementation:** `swarmsense_transport.c` is a mock ring buffer with 8-entry queue, 16-byte max payload. Not a real network transport. ESPNOW backend exists in separate file but is selected via kconfig, not via runtime API.

---

### 5. swarmsense_memory_policy (updated)

**Path:** `firmware/esp32s3_swarmsense/components/swarmsense_memory_policy/`

| Feature | Status |
|---------|--------|
| Role-aware API added | YES — `mem_policy_*` functions present |
| PERCEPTION_HAR enum | YES |
| PERCEPTION_CWRU enum | YES |
| PERCEPTION_FUSION enum | MISSING ❌ — only `PERCEPTION_HAR=1`, `PERCEPTION_CWRU=2` present; `PERCEPTION_FUSION` not defined |

**Enums present:**
```c
typedef enum {
    AUTOROLE_ROLE_INVALID = 0,
    AUTOROLE_ROLE_PERCEPTION_HAR = 1,
    AUTOROLE_ROLE_PERCEPTION_CWRU = 2,
    AUTOROLE_ROLE_PERCEPTION_FUSION = 3,  // <-- MISSING from codebase
    AUTOROLE_ROLE_PERCEPTION_MAX = 4,
    AUTOROLE_ROLE_ROUTER = 100,
    AUTOROLE_ROLE_HOT_EXPERT = 101,
    AUTOROLE_ROLE_COLD_EXPERT = 102,
} autorole_role_id_t;
```

**Files present:**
- `include/swarmsense_memory_policy.h` ✅
- `swarmsense_memory_policy.c` ✅
- `CMakeLists.txt` ✅
- `Kconfig.projbuild` ✅

---

## Partition Tables

### partitions_autorole.csv

```csv
Name,         Type, SubType, Offset,   Size,     Flags
nvs,          data, nvs,     0x9000,  0x40000,
phy_init,     data, phy,     0xd000,  0x1000,
factory,      app,  factory, 0xe000,  0x300000,
backbone_model, data, fat,   ,        0x100000,
role_heads,   data, fat,     ,        0x100000,
role_registry, data, nvs,    ,        0x10000,
```

**Issues:**
- `nvs` has no physical offset — should be `0x9000` (present) but offset field is blank (treated as next-fit)
- `phy_init` offset `0xd000` is after nvs (0x9000 + 0x40000 = 0x49000) — **INCORRECT** ⚠️
- `factory` offset `0xe000` is before `nvs` ends — **OVERLAP** ⚠️
- `backbone_model`, `role_heads`, `role_registry` have no offset — auto-assigned, likely correct
- Comment in file says "bootloader=0x1000, partition_table=0x8000" but these are NOT listed as partitions — they are separate from the CSV

**Verdict:** INVALID CSV — factory/phy_init/nvs offsets are inconsistent with ESP-IDF partition table layout. The `factory` partition starting at `0xe000` (56KB) would overlap with where nvs (0x9000 + 0x40000 = 0x49000) ends.

### partitions_autorole_release.csv

```csv
Name,         Type, SubType, Offset,   Size,     Flags
nvs,          data, nvs,     0x9000,  0x40000,
phy_init,     data, phy,     0xd000,  0x1000,
factory,      app,  factory, 0xe000,  0x200000,
backbone_model, data, fat,   ,        0x100000,
role_heads,   data, fat,     ,        0x100000,
role_registry, data, nvs,    ,        0x10000,
```

**Same offset overlap issues** as above. Additionally, `backbone_model` FAT partition has no subtype specified (should be `fat`, file shows it but may be unrecognized).

**Verdict:** INVALID CSV — same overlap problem as profiler CSV.

**Correct layout for ESP32-S3 with 8MB flash:**
```
0x1000     bootloader
0x8000     partition_table
0x10000    nvs (256KB)
0x50000    phy_init (4KB)
0x51000    factory (2MB release / 3MB profiler)
...        other partitions
```

---

## Compilation Concerns

### C Syntax Check

All `.c` and `.cpp` files reviewed — no obvious syntax errors found:
- `autorole_model_store.c` — clean C, proper includes, no obvious errors
- `role_protocol.c` — clean C, proper includes
- `swarmsense_model_stub.c` — clean C
- `swarmsense_transport.c` — clean C, proper ring buffer implementation
- `swarmsense_model_profiler.cpp` — clean C++, proper TFLM conditional compilation with `#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM`

### Header Include Chains

**autorole_model_store.h:**
- Includes only `<stdint.h>`, `<stddef.h>` — no chain to esp_timer/FATFS ✅
- Clean — builds without ESP-IDF headers

**swarmsense_role_protocol.h:**
- Includes only `<stdint.h>`, `<stddef.h>` — no chain to esp_timer/FATFS ✅
- Clean — builds without ESP-IDF headers

**swarmsense_model.h:**
- Includes only `<stdint.h>` — no chain to esp_timer/FATFS ✅
- Clean

### gcc -fsyntax-only

Not run — gcc on this server is not configured for ESP-IDF cross-compilation and cannot parse ESP-IDF headers. Syntax check requires Windows + ESP-IDF toolchain.

---

## Windows Build Command

```bat
:: On Windows with ESP-IDF 5.x installed
cd firmware\esp32s3_swarmsense

:: Set target first time
idf.py set-target esp32s3

:: Profiler build with AutoRole v3
idf.py -B build_v3_autorole -DAUTOROE_MODEL_PROFILER_MODEL=DSCNN_V2_SMALL_INT8 build
```

**Note:** The cmake flag spelling is `AUTOROE_MODEL_PROFILER_MODEL` (not `AUTOROE`). Verified in `swarmsense_model_profiler.cpp` line 220: `strcmp(s_models[i].name, CONFIG_AUTOROE_MODEL_PROFILER_MODEL)`.

---

## Skipped

- **Full ESP-IDF build:** SKIPPED — `idf.py` not available on server
- **Board profiling:** SKIPPED — requires real ESP32-S3 hardware
- **PSRAM hot/cold measurement:** SKIPPED — requires real PSRAM hardware

---

## Critical Issues Summary

| Issue | Severity |
|-------|----------|
| `PERCEPTION_FUSION` enum missing from `swarmsense_memory_policy.h` | MEDIUM |
| Partition CSV offsets overlap (factory at 0xe000 overlaps nvs at 0x49000) | HIGH |
| `espdl_model.h` / `espdl_model.c` not present (different naming from plan) | LOW |
| `model_data_int8/` has no real int8 model data | MEDIUM |
| Role protocol is stub — encode/decode return NOT_IMPLEMENTED | MEDIUM |

**Recommendation:** Fix partition table offsets before flashing. The overlap between `nvs` and `factory` will cause boot failure on real hardware.
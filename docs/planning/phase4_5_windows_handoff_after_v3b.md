# Phase 4.5 Windows Handoff — After Phase 4.4-v3b

**Date:** 2026-05-02
**Agent:** firmware-build-agent (Phase 4.4-v3b)
**Next Agent:** windows-build-agent (Phase 4.5)

---

## Branch to Pull

```bat
git fetch origin
git checkout main
git pull origin main
git log --oneline -n 3
```

Confirm output:
```
9fa1496 feat: add Phase 4.4-v3 AutoRole role architecture and dual runtime
6625bbc docs: add advisor stage progress report
e531a55 fix: resolve app_main.c build errors from Phase 3.5 subagent work
```

**HEAD should be at commit 9fa1496** before starting Phase 4.5 build verification.

---

## What to Expect After Pull

After `git checkout main && git pull origin main`:

- `firmware/esp32s3_swarmsense/components/autorole_model_store/` — new component (Flash-as-Model-Store stub)
- `firmware/esp32s3_swarmsense/components/swarmsense_protocol/role_protocol.c` — new role auction protocol stub
- `firmware/esp32s3_swarmsense/components/swarmsense_protocol/include/swarmsense_role_protocol.h` — new header
- `firmware/esp32s3_swarmsense/components/swarmsense_model/` — updated (swarmsense_model_stub.c present)
- `firmware/esp32s3_swarmsense/components/swarmsense_model/model_data_int8/` — directory exists (README only, no real weights)
- `firmware/esp32s3_swarmsense/components/swarmsense_memory_policy/` — role-aware API added
- `firmware/esp32s3_swarmsense/components/swarmsense_transport/` — backend selection API present
- `firmware/esp32s3_swarmsense/partitions_autorole.csv` — profiler partition table
- `firmware/esp32s3_swarmsense/partitions_autorole_release.csv` — release partition table

---

## Build Order

### Step 1: Stub Build (No Model)

```bat
idf.py -B build_v3_stub build
```

**Purpose:** Verify firmware skeleton compiles, all components register, includes resolve, Kconfig options parse correctly.

**Expected outcome:**
- All CMakeLists.txt registers without missing REQUIRES
- No linker errors for missing `esp_timer`, `fatfs`, `nvs_flash` (stub components don't use them at link time)
- Boot output: `PROFILER_INIT_OK`, `BOOT_METRICS`

---

### Step 2: CNN1D_SMALL_INT8 Build

```bat
idf.py -B build_v3_cnn1d_int8 -DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_INT8 build
```

**Purpose:** INT8 inference on known-working model (small enough to fit in 32KB arena).

**Expected outcome:**
- Builds with `swarmsense_model_profiler.cpp` in TFLM mode (if model data available)
- Arena allocation: CNN1D_SMALL -> 32KB tensor arena
- Inference: ~5-10ms per invoke on ESP32-S3

**Note:** Without real quantized model data in `model_data_int8/`, this will build but run stub inference. Real TFLM model requires TensorFlow conversion on Windows first.

---

### Step 3: DSCNN_V2_SMALL_INT8 Build

```bat
idf.py -B build_v3_dscnn_int8 -DAUTOROE_MODEL_PROFILER_MODEL=DSCNN_V2_SMALL_INT8 build
```

**Purpose:** INT8 on larger DS-CNN model (used in Phase 2/3 for CWRU and HAR).

**Expected outcome:**
- Arena allocation: DSCNN_V2_SMALL -> 64KB tensor arena
- Inference: ~15-30ms per invoke on ESP32-S3

---

## Partition Selection

### Profiler Build (default)
```bat
idf.py -B build_v3_autorole build
```
Uses `partitions_autorole.csv` (3MB factory, 1MB backbone_model, 1MB role_heads, 64KB role_registry).

### Release Build
```bat
idf.py -B build_v3_autorole_release -DIDF_FILE_RUNNING=partitions_autorole_release.csv build
```
Uses `partitions_autorole_release.csv` (2MB factory, same storage partitions).

### Clear Build on Partition Change
```bat
idf.py -B build_name fullclean
idf.py -B build_name set-target esp32s3
idf.py -B build_name build
```
Always run `fullclean` and `set-target` when switching partition CSVs.

---

## Arena Test Matrix

| Model | Arena Size | Expected Result |
|-------|------------|-----------------|
| CNN1D_SMALL_INT8 | 32KB | Should pass — small model fits |
| CNN1D_SMALL_INT8 | 64KB | Should pass — generous margin |
| DSCNN_V2_SMALL_INT8 | 64KB | Should pass — Phase 3.7 verified |
| DSCNN_V2_SMALL_INT8 | 128KB | Should pass — extra margin |

**Test command after flashing:**
```
# Monitor serial output
idf.py -p COM3 monitor

# Expected CSV output:
# CSV_PROFILER_STUB,<invoke_us>,<heap_free>,<heap_min>
# or with TFLM:
# MODEL_PROFILER_RESULT invoke_us=<val> arena_bytes=<val> ...
```

---

## Role Protocol Smoke Test

After flashing with `AUTOROE_ROLE_PROTOCOL_ENABLED=y`:

**Test encode:**
```c
role_msg_t msg = { .node_id = 1, .role_claim = 1, .role_bid = 0.85f, .auction_round = 0 };
uint8_t buf[16];
int ret = role_encode_msg(&msg, buf, sizeof(buf));
// ret should be 16 (ROLE_PROTOCOL_MSG_SIZE)
```

**Test decode:**
```c
role_msg_t decoded;
int ret2 = role_decode_msg(&decoded, buf, 16);
// ret2 should be 0 (success)
```

**Note:** `role_encode_msg` and `role_decode_msg` currently return `ROLE_ERR_NOT_IMPLEMENTED` — smoke test will FAIL until Phase 4.5 implements real protocol encoding.

---

## Transport Backend Smoke Test

After flashing:

**ESP-NOW backend** (from Phase 3.6/3.7):
- `swarmsense_transport_send()` with ESPNOW configured should transmit
- Monitor serial for `SEND seq=X label=Y conf=Z margin=W`

**UDP backend**:
- `swarmsense_transport_send()` with UDP configured returns `TRANSPORT_ERR_NOT_IMPLEMENTED`
- Expected: send fails gracefully with error log

**BLE backend**:
- No BLE transport found in Phase 4.4-v3b — stub only

---

## NOT Included in v3b (Future Work)

The following are planned but NOT implemented in Phase 4.4-v3b:

1. **PSRAM hot/cold offload** — requires real PSRAM measurement on hardware. Stub API exists (`mem_policy_assign_hot_cold()`) but no real PSRAM allocation.

2. **Role head loading from Flash** — `autorole_model_store` is a mock stub. In production, needs FATFS mount, real model reading from `backbone_model` and `role_heads` partitions.

3. **Real INT8 model data** — `model_data_int8/` directory exists but contains only `README.md`. No `.tflite` files or `model_data.cc` for CNN1D or DSCNN_V2 quantized models.

4. **PERCEPTION_FUSION role enum** — referenced in documentation but not defined in `swarmsense_memory_policy.h`.

5. **espdl_model.h / espdl_model.c** — no such files in `swarmsense_model/` component. Build will use `swarmsense_model.h` and `swarmsense_model_stub.c` instead.

---

## Don't Forget

- **Run `idf.py set-target esp32s3`** before first build — required even if already set, ensures cmake config is regenerated
- **Use correct partition CSV** via `-DIDF_FILE_RUNNING=partitions_autorole.csv` for profiler builds
- **Do NOT commit `build_v3_*` directories** — they contain build artifacts and binary sizes
- **Clear build on partition change:** `idf.py -B build_name fullclean` — stale cmake files cause mysterious build failures
- **Use `-DAUTOROE_MODEL_PROFILER_MODEL=<MODEL_NAME>`** cmake variable to select model, not environment variables
- **ESP-IDF 5.x required** — Phase 4.4-v3 uses features from ESP-IDF 5.x (esp_timer, esp_heap_caps)

---

## Next Steps

1. On Windows: pull main, verify commit 9fa1496
2. Run Step 1 stub build — verify skeleton compiles
3. Run Steps 2-3 with different model/arena combinations
4. Flash and monitor CSV output for heap/invoke metrics
5. If stub build passes: proceed to Phase 4.6 (real model data generation on Windows + TensorFlow)
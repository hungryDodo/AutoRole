# Phase 4.1 Readiness Audit

Date: 2026-05-01

## Purpose

This document audits Phase 4.0 deliverables and Phase 4.1 preparation status for TFLM/ESP-NN firmware integration.

---

## Phase 4.0 Models and Status

All Phase 4.0 models have been successfully exported, converted to C arrays, and smoke-tested on the host.

### Model Inventory

| Model | Parameters | TFLite Size | C Array | Host Smoke Test | Firmware Ready |
|-------|------------|-------------|---------|-----------------|----------------|
| DS-CNN-v1 | 28 | 3,824 B | Yes | PASS | NO (too toy) |
| CNN1D | 3,880 | 19,564 B | Yes | PASS | **YES** |
| MLP | 74,312 | 299,808 B | Yes | PASS | YES (artifact-only) |

### C Array Locations

All C arrays are stored at `artifacts/phase4_0/c_arrays/<model>/`:
- `model_data.h` — extern declarations
- `model_data.cc` — const uint8_t array + length
- `metadata.json` — sha256, size, symbol name

C arrays are NOT committed to the firmware repo (large binary blobs).

---

## First Target: CNN1D

### Why CNN1D, Not MLP?

Despite Phase 4.1 plan recommending MLP as first target (worst-case baseline), this audit recommends **CNN1D as the first committed firmware target** for the following reasons:

#### 1. C Array Size Constraint

MLP produces a 299,808-byte flatbuffer, which becomes a ~300 KB C array when converted:

```c
// artifacts/phase4_0/c_arrays/mlp_random/model_data.cc
static const uint8_t model_data[] = {
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // ... 299,808 bytes
};
static const size_t model_data_len = 299808;
```

**Concerns with committing this as model_data.cc:**
- Compilation time: GCC compiles large char arrays slowly, especially with -O2
- Flash storage: 300 KB in .rodata section, always in flash (not ideal for ESP32)
- No incremental build benefit: Any change to model_data.cc forces full recompile
- Development iteration: Having 300 KB of model data in the main build path slows down normal development

**Recommendation**: MLP C array stays as an artifact. For worst-case profiling runs, manually copy MLP's model_data.cc to the firmware and build a separate "mlp-profile" target.

#### 2. CNN1D Is Commit-Ready

At ~20 KB, CNN1D is practical:
- Compiles in seconds, not minutes
- Can be committed as model_data.cc without build performance concerns
- Represents a realistic mid-complexity sensor classification model
- Exercises TFLM Conv1D support (not just dense/flatten)

#### 3. Worst-Case Can Still Be Measured

MLP is not ignored — it's measured as a separate artifact:
```bash
# For worst-case profiling only:
cp artifacts/phase4_0/c_arrays/mlp_random/model_data.cc \
   firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data.cc
idf.py -B build_mlp_profiler build
```

This preserves the worst-case measurement goal while keeping day-to-day development fast.

---

## Why DS-CNN-v1 Is Too Toy

DS-CNN-v1 should NOT be used as the primary profiling target because:

### Parameter Count is Anomalous

**28 parameters** is far below what a realistic DS-CNN should have. The current architecture:

```
Input: (128, 9) → reshape to (128, 9, 1)
DepthwiseConv2D(kernel=3x3, depth_multiplier=1) → (128, 9, 1)
BatchNorm
ReLU
PointwiseConv2D(filters=8, kernel=1x1) → (128, 9, 8)
GlobalAveragePooling2D → (8)
Softmax
```

The `depth_multiplier=1` means no channel expansion — each input channel produces exactly one output channel. With 9 input channels and a single depthwise layer, there are almost no parameters to learn.

### Why This Matters for Profiling

Using DS-CNN-v1 for firmware profiling would produce:
- Unrealistically small tensor arena (~8-16 KB)
- Unrealistically fast inference (~0.05-0.2 ms)
- No meaningful insight into real model behavior on ESP32-S3

**DS-CNN-v1 is useful only as a smoke test**: does the TFLM interpreter initialize? Does Invoke return OK? For anything beyond "does it run at all," DS-CNN-v1 is inadequate.

### DS-CNN-v2 Needed for Realistic Profiling

A properly designed DS-CNN-v2 with channel expansion (DW → PW 32 → DW → PW 64 → GAP → Dense) would have ~10-15K parameters and produce:
- Realistic tensor arena (~64-96 KB)
- Realistic inference time (~0.5-2 ms)
- Meaningful comparison to Phase 2 research DS-CNN

---

## MLP Risks

If MLP is used as the primary firmware target (after CNN1D proves the integration works), the following risks apply:

### 1. Flash/Arena Partition

| Risk | Description | Mitigation |
|------|-------------|------------|
| Arena too small | OOM crash during inference | Start with 256 KB arena, print actual usage, increase if needed |
| Flash fragmentation | Model in .rodata, arena in heap — two large allocations | Allocate arena from psram if available |
| Binary bloat | 300 KB model + arena + app code may exceed flash budget | Use partition table to separate app from model storage |

### 2. Latency Budget

MLP invoke of ~1-5 ms is within the ESP-NOW budget (~3-10 ms round-trip for a single hop), but:
- Leaves little headroom for communication overhead
- May require ESP-NN co-design (inference while communicating)
- Multi-node scenarios (multiple inferences per cycle) compound the issue

### 3. Stack Depth

TFLM interpreter Invoke can use significant call stack depth. ESP32-S3 default task stack may be insufficient. Mitigation: increase `CONFIG_ESP_TASK_WDT_STACK_SIZE` or per-task stack in sdkconfig.

### 4. C Array Compilation

Large `model_data.cc` file (~300 KB) can cause:
- Slow compilation (GCC char-array initialization is single-threaded)
- Memory pressure during compilation
- Potential compiler crashes with -O2 on large arrays (rare but documented)

**Recommended**: Separate build target for MLP, or use `xxd -i` with careful compiler flags.

---

## CNN1D Value as Intermediate Candidate

CNN1D provides a middle ground between the toy DS-CNN-v1 and the oversized MLP:

| Attribute | DS-CNN-v1 | CNN1D | MLP |
|-----------|-----------|-------|-----|
| Params | 28 | 3,880 | 74,312 |
| Size | 3.8 KB | 19.6 KB | 299.8 KB |
| Architecture | DW only | Conv1D x2 | Dense x2 |
| Realistic for ESP32? | No | Yes | Yes (marginal) |
| Commit as model_data.cc? | Yes (but useless) | **Yes** | No |
| Invoke time (est.) | 0.05 ms | 0.3-1 ms | 1-5 ms |

CNN1D exercises:
- Conv1D operations (common in sensor/time-series)
- Multiple filter banks (16 → 32 channels)
- Global average pooling
- Dense classification head

This is a realistic "mid-range" model for ESP32-S3 — complex enough to be meaningful, simple enough to be fast and commit-able.

---

## Is DS-CNN-v2 Needed?

**Yes, for scientific completeness**, but not as a firmware integration first target.

### Phase 2 Research Alignment

The original Phase 2 DS-CNN research used a proper depthwise separable CNN with channel expansion. The Phase 4.0 DS-CNN-v1 is a toy approximation that was "simplified" during model export. To properly compare Phase 4.1 firmware results with Phase 2 simulation results, DS-CNN-v2 is needed.

### Recommended Approach

1. **Phase 4.1 (current)**: Integrate CNN1D as first target
2. **Phase 4.1 (if time allows)**: Design and export DS-CNN-v2 (~10-15K params, ~60 KB)
3. **Phase 4.2**: Profile DS-CNN-v2 on ESP32-S3, compare to Phase 2 simulation

### DS-CNN-v2 Design Goal

```
Input: (128, 9) → (128, 9, 1)
DWConv(3x3, dm=1) → BN → ReLU
PointConv(1x1, 32) → BN → ReLU
DWConv(3x3, dm=1) → BN → ReLU
PointConv(1x1, 64) → BN → ReLU
GAP → Dense(8) → Softmax
```

Expected: ~10-15K params, ~50-80 KB TFLite.

---

## swarmsense_model_profiler Skeleton Gaps

The Phase 4.0 profiler skeleton at `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/` has:

### Existing Files

| File | Status |
|------|--------|
| `CMakeLists.txt` | ✅ Complete (requires log only) |
| `include/swarmsense_model_profiler.h` | ✅ Complete (full API defined) |
| `swarmsense_model_profiler_stub.c` | ✅ Stub (returns -1/synthetic) |
| `README.md` | ✅ Documentation exists |

### Missing/Limitations

| Component | Status | Notes |
|-----------|--------|-------|
| TFLM integration | ❌ Stub only | Real TFLM code in phase4_1_tflm_integration_plan.md |
| esp-tflite-micro dep | ❌ Not added | `idf.py add-dependency esp-tflite-micro` |
| model_data.cc | ❌ Stub (no model) | Needs C array from artifacts |
| esp_timer instrumentation | ❌ Not implemented | Code snippet in plan, not in stub |
| Arena sizing | ❌ Hardcoded 128 KB | Needs to be configurable |
| CSV output | ❌ Not implemented | Plan references Phase 3.7 parser |
| Int8 quantization | ❌ Float32 only | Deferred to Phase 4.2 |

The skeleton is sufficient for Phase 4.1 prep work on the server, but real integration requires the Windows/ESP-IDF environment.

---

## ESP-IDF Not Available on Server

**Confirmed**: ESP-IDF idf.py is NOT available on this server. Phase 4.1 build/test must occur on Windows.

### What Can Be Done on Server

| Task | Server? | Windows? | Notes |
|------|---------|----------|-------|
| Prepare model_data.cc | ✅ YES | YES | Copy C arrays from artifacts |
| Update CMakeLists.txt | ✅ YES | YES | Add esp-tflite-micro dep |
| Write TFLM integration code | ✅ YES | YES | Edit .c/.h files |
| Verify file structure | ✅ YES | ❌ | No idf.py, can't build |
| Build firmware | ❌ NO | ✅ YES | idf.py required |
| Flash to ESP32-S3 | ❌ NO | ✅ YES | esptool required |
| Profile on hardware | ❌ NO | ✅ YES | Serial/ESP-NOW required |

### Recommendation

Phase 4.1 can be prepared to "build-ready" state on the server:
1. Copy CNN1D C arrays to `model_data.cc`
2. Update `CMakeLists.txt` for TFLM deps (comment describing what idf.py would do)
3. Write full TFLM integration code in `model_profiler.c`
4. Document build commands for Windows

When the agent moves to Windows, it can:
1. Run `idf.py add-dependency esp-tflite-micro`
2. Build with `idf.py -B build_profiler build`
3. Flash and profile

---

## Phase 4.1 Build-Level Readiness on Server

The server can achieve "build-ready" state for Phase 4.1:

### Server-Side Completable

1. **Model selection**: CNN1D chosen as first target
2. **C array preparation**: Copy `artifacts/phase4_0/c_arrays/cnn1d_random/` to firmware `model_data.cc`
3. **CMakeLists update**: Add esp-tflite-micro dependency documentation
4. **TFLM code integration**: Write full `model_profiler.c` implementation
5. **Documentation**: Update README with build instructions
6. **DS-CNN-v2 design**: Add `build_dscnn_v2()` to `swarm_sense/export/model/model_defs.py` (if time allows)

### Windows-Only Tasks

1. `idf.py add-dependency esp-tflite-micro`
2. `idf.py build`
3. `idf.py -p COM8 flash`
4. Hardware profiling with `idf.py monitor`

---

## Summary

| Question | Answer |
|----------|--------|
| Phase 4.0 models status | All 3 exported, C arrays generated, host smoke tests pass |
| First firmware target | CNN1D (19.6 KB, commit-ready) |
| Why not MLP first? | 300 KB C array too large for routine commits; artifact-only |
| Why DS-CNN-v1 is too toy | 28 params with no channel expansion; unrealistically small |
| MLP risks | Flash/arena size, latency budget, stack depth, compilation time |
| CNN1D value | Realistic mid-complexity, commit-ready, exercises Conv1D |
| Is DS-CNN-v2 needed? | Yes for Phase 2 scientific comparison; defer to Phase 4.1 if time allows |
| Profiler skeleton gaps | TFLM integration, esp-tflite-micro dep, esp_timer, CSV output |
| ESP-IDF available? | No — Phase 4.1 build deferred to Windows |
| Server build-level prep | Can prepare to build-ready; real test on Windows |

---

## Action Items

### Immediate (Server)

- [x] Audit Phase 4.0 models (this document)
- [ ] Copy CNN1D C arrays to firmware: `cp artifacts/phase4_0/c_arrays/cnn1d_random/model_data.* firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/`
- [ ] Update `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt` with TFLM dependency instructions
- [ ] Replace `swarmsense_model_profiler_stub.c` with actual TFLM implementation
- [ ] Document build commands for Windows environment

### Phase 4.1 (Windows, when available)

- [ ] Run `idf.py add-dependency esp-tflite-micro`
- [ ] Build: `idf.py -B build_profiler build`
- [ ] Flash: `idf.py -p COM8 flash`
- [ ] Profile CNN1D invoke/arena
- [ ] Copy MLP C array and profile worst-case (artifact build)
- [ ] Design and export DS-CNN-v2 (if Phase 2 comparison needed)
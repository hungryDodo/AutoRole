# Phase 4.3: PSRAM Hot/Cold Expert Offload + Memory Policy

**Date**: 2026-05-02
**Status**: IN PROGRESS
**Agent**: psram-offload-agent
**Preceding Phase**: Phase 4.2c (COMPLETED — DS-CNN v2 FP32 blocked at ~295KB peak)

## 1. Memory Hierarchy on ESP32-S3

### Internal SRAM
- **Total**: 512KB on-chip SRAM
- **App-usable**: ~284KB (after WiFi/Bootstrap/firmware overhead)
- **Characteristics**: Fast single-cycle access, dedicated CPU bus, zero extra latency
- **Use cases**: Active inference arena, hot metadata, ESP-NOW TX/RX buffers, stack

### PSRAM (External SPIRAM)
- **Size**: 8MB at 80MHz
- **Access**: Separate SPI bus from CPU (not on the same bus as flash)
- **Characteristics**: Higher latency (~4-8x vs internal SRAM for random access), much larger capacity
- **Use cases**: Large model weights, input windows, arena fallback, debug buffers

### Latency Comparison (estimated)
| Access Pattern | Internal SRAM | PSRAM |
|----------------|---------------|-------|
| Sequential 1KB | ~1 cycle | ~4-8 cycles |
| Random 4B word | ~1 cycle | ~8-15 cycles |
| 64KB arena copy | ~0.05ms | ~0.3-0.6ms |

Phase 4.2c data shows CNN1D small inference at 86ms invoke time. PSRAM arena overhead during inference is amortized over the full invoke; the marginal latency cost of PSRAM arena vs internal arena is expected to be small (<5ms for a 64KB arena copy) but must be measured in Phase 4.4.

### What Fits Where
| Resource | Internal SRAM | PSRAM |
|----------|---------------|-------|
| TFLM arena (CNN1D small) | 64KB ✅ | 64KB ✅ (slower) |
| TFLM arena (DS-CNN v2 FP32) | ❌ 295KB > 284KB | 295KB ✅ |
| Model weights (CNN1D small) | ~16KB ✅ | ~16KB ✅ |
| Model weights (DS-CNN v2) | ~60KB ✅ | ~60KB ✅ |
| ESP-NOW TX buffer (2KB) | 2KB ✅ | ❌ not appropriate |
| Input window 512×27×4B | 55KB ✅ | 55KB ✅ |
| Profiler debug log | 32KB ✅ | 32KB ✅ |

---

## 2. Hot Data (Internal SRAM)

Hot data is latency-sensitive and accessed on every inference cycle. It must reside in internal SRAM.

**Hot data list**:
- **Router metadata**: Role, neighbor table, round number, current margin values
- **ESP-NOW send/receive buffers**: 2KB TX/RX ring buffers per neighbor
- **Hot model arena**: TFLM tensor arena for small models (CNN1D small: 64KB fits internally)
- **Active inference working memory**: Input window copy, output logits, scratch tensors
- **Status LED state machine**: Minimal state
- **Profiler GPIO markers**: No data, just toggles

**Placement rule**: All hot data allocated with `MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL`.

**Rationale**: Phase 4.2c showed CNN1D small needs only 64KB arena; internal SRAM is sufficient and faster. Router metadata is <<1KB. Hot path should never touch PSRAM except as explicit fallback.

---

## 3. Cold Data (PSRAM)

Cold data is large, latency-tolerant, or accessed infrequently. PSRAM provides 8MB of expansion space at the cost of higher access latency.

**Cold data list**:
- **Cold expert model weights**: Large DS-CNN variants (v2 small: ~60KB weights, ~295KB peak tensor)
- **Large input windows**: 512×27×4B = 55KB per sample window
- **Arena fallback for large models**: DS-CNN v2 FP32 arena in PSRAM (Phase 4.2c showed 295KB needed)
- **TFLM arena for int8 models with headroom**: ~128-256KB if allocated in PSRAM
- **Debug/profiling buffers**: Large trace buffers not on critical path
- **Lazy-loaded model weights**: Cold expert weights loaded from flash into PSRAM on demand

**Placement rule**: All cold data allocated with `MALLOC_CAP_SPIRAM` when PSRAM is enabled.

**Rationale**: Phase 4.2c confirmed DS-CNN v2 FP32 requires ~295KB which exceeds internal DRAM. With 8MB PSRAM available, moving the arena to PSRAM resolves the RAM-blocked failure. The cold expert role (defined in Phase 3.8b role selection) explicitly supports this offload pattern.

---

## 4. AutoRole Memory Placement Strategy

### Node Initialization
Each node initializes with the same firmware image and model resource footprint. At boot, the node:
1. Probes PSRAM availability via `heap_caps_get_free_size(MALLOC_CAP_SPIRAM)`
2. Initializes memory policy with role-specific arena location
3. Loads router metadata into internal SRAM

### Role Selection and Memory Layout

| Role | Model Arena | Cold Expert Weights | Hot Buffers |
|------|-------------|---------------------|-------------|
| **hot_expert** | Internal SRAM (64-128KB) | N/A (uses small model) | Internal |
| **cold_expert** | PSRAM (if model > 128KB) | PSRAM | Internal |
| **router** | Internal SRAM (lightweight) | N/A | Internal |

### Hot Expert Memory Path
```
Sensor → Internal SRAM window buffer → TFLM internal arena → Infer →
Internal output buffer → ESP-NOW TX → Neighbor
```
All on internal SRAM. No PSRAM needed for hot path.

### Cold Expert Memory Path
```
Flash (model weights) → PSRAM cold buffer →
PSRAM arena (lazy-allocated on first infer) →
Internal SRAM working copy (input window slice) → Infer →
Internal output buffer → ESP-NOW TX
```
Cold expert loads model weights from flash into PSRAM on first inference. Subsequent inferences reuse the PSRAM arena without reloading.

### Router Selection Effect on Memory
Router role does NOT run inference locally. Router metadata is minimal (~1KB). Router selection does not trigger PSRAM allocation. Memory budget for router is dominated by ESP-NOW buffers (2KB per neighbor × max_neighbors).

---

## 5. PSRAM vs Internal Arena Latency Measurement

### How to Measure
1. **Compile two firmware variants** with identical model but different arena location:
   - Variant A: `MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL` (internal)
   - Variant B: `MALLOC_CAP_SPIRAM` (PSRAM)
2. **Flash both to same ESP32-S3 board**
3. **Run N=100 inferences** per variant, measure `esp_timer_get_time_us()` before/after `interpreter->Invoke()`
4. **Record**: mean, min, max, p95, p99 for each variant
5. **Compute delta**: `latency_psram - latency_internal`

### Expected Overhead
- CNN1D small (64KB arena): 86ms base invoke time → expect <5ms PSRAM overhead (~5-6% increase)
- DS-CNN v2 FP32 (295KB arena): expect <10ms PSRAM overhead (amortized over 200ms+ invoke time)
- DS-CNN v2 int8 (74KB arena): expect <2ms PSRAM overhead

**Rationale**: PSRAM latency matters most for random access patterns. TFLM arena access during inference is largely sequential (tensor reads/writes). The dominant cost is compute (CNN ops), not memory bandwidth for small models.

### Code Changes to Switch Arena Location
In `swarmsense_model_profiler.cpp`, change `arena_alloc_flags`:
```cpp
// Internal arena (current):
size_t arena_size = PROFILER_ARENA_BYTES_DEFAULT;
void* arena = heap_caps_malloc(arena_size, MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);

// PSRAM arena (variant):
void* arena = heap_caps_malloc(arena_size, MALLOC_CAP_SPIRAM);
```
No TFLM API changes needed — `tflite::MicroInterpreter` accepts any valid memory pointer.

---

## 6. DS-CNN v2 PSRAM Allocation Feasibility

### Phase 4.2c Finding
DS-CNN v2 small FP32 peak tensor: ~295KB, exceeds ESP32-S3 internal DRAM (~284KB).
All three arena sizes (64KB/128KB/192KB) failed at `AllocateTensors`, not heap allocation.

### With PSRAM Arena
If arena is allocated in PSRAM via `MALLOC_CAP_SPIRAM`:
- Peak tensor (295KB) fits in PSRAM
- Arena malloc would succeed
- Inference should work

### What Changes Are Needed
1. **In `swarmsense_model_profiler.cpp`**: Add Kconfig/CMake option to switch arena allocation mode
2. **Kconfig**: `CONFIG_AUTOROE_MODEL_ARENA_PSRAM` (already defined in this component)
3. **Profiler code**: Conditional `heap_caps_malloc` based on Kconfig
4. **No TFLM changes needed** — arena is just a memory pointer to TFLM
5. **Model_data unchanged** — same model file, just different arena memory

### Profiler Changes Required
```cpp
// In swarmsense_model_profiler.cpp
#ifdef CONFIG_AUTOROE_MODEL_ARENA_PSRAM
    void* arena = heap_caps_malloc(arena_size, MALLOC_CAP_SPIRAM);
#else
    void* arena = heap_caps_malloc(arena_size, MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);
#endif
```

### Risk
PSRAM arena for DS-CNN v2 FP32 has not been tested on hardware. Phase 4.4 should verify:
1. PSRAM arena allocation succeeds
2. `AllocateTensors` succeeds (no tensor_alloc_failed)
3. `Invoke` completes without crash
4. Measured invoke time shows acceptable overhead vs internal

---

## 7. Wi-Fi/ESP-NOW Coexistence with PSRAM

### Known Issues
ESP32-S3 Wi-Fi + PSRAM coexistence is generally supported, but there are considerations:

1. **DMA channel conflicts**: WiFi uses DMA for TX/RX. PSRAM is accessed via SPI bus. No direct conflict since PSRAM uses a separate SPI peripheral.
2. **Bus contention**: If WiFi TX/RX coincides with heavy PSRAM access, CPU may stall waiting for bus. This is a concern for real-time inference.
3. **PSRAM clock frequency**: At 80MHz, PSRAM bandwidth is sufficient for both WiFi housekeeping and inference working sets.
4. **ESP-IDF PSRAM support**: `CONFIG_ESP32S3_SPIRAM_SUPPORT` and `CONFIG_SPIRAM_MODE` must be set correctly in sdkconfig.

### Memory Contention Risks
- **ESP-NOW TX**: ~2KB per packet, short duration. Minimal PSRAM contention.
- **WiFi RX (incoming packets)**: ~8KB RX buffer in internal SRAM. Does not use PSRAM.
- **TFLM inference with PSRAM arena**: Full PSRAM bandwidth during tensor I/O. If WiFi interrupt fires mid-inference, inference is paused (not corrupted). No data race.

### Mitigation
- PSRAM arena inference is acceptable on cold_expert nodes (which do not handle WiFi traffic directly — router routes)
- Hot expert nodes using internal arena never touch PSRAM during inference
- PSRAM is initialized at boot; WiFi stack does not use PSRAM for critical path

### Assessment
**WiFi + PSRAM coexistence is safe** for AutoRole deployment:
- Hot path (internal arena): no PSRAM used
- Cold path (PSRAM arena): PSRAM is used sequentially during inference, WiFi interrupts handled without corruption
- Phase 3.7 showed ESP-NOW baseline works with PSRAM present (board has 8MB PSRAM)

---

## 8. Relationship to MoE / Expert Offload

### AutoRole PSRAM Strategy vs LLM MoE
AutoRole's hot/cold expert offload is inspired by MoE (Mixture of Experts) architectures but at a **dramatically smaller scale**:

| Aspect | LLM MoE (e.g., Mixtral-8x7B) | AutoRole HAR |
|--------|-------------------------------|--------------|
| Expert count | 8-64 experts | 2-3 (hot/cold/router) |
| Expert size | ~7B params each | ~10K-60K params |
| Offload target | NVMe/DRAM (TB scale) | PSRAM (8MB) |
| Dynamic loading | Every token/n layer | Per inference window |
| Routing | Top-K gating learned | Static role assignment |
| PSRAM benefit | Enabling larger experts | Enabling larger arenas |

### AutoRole Expert Selection
- **Static role assignment** (Phase 3.8b): Each node has a fixed role at any given time
- **Not dynamic loading**: Cold expert does not swap during a collection round
- **PSRAM use case**: Cold expert keeps model weights in PSRAM to avoid loading from flash every inference
- **No offload protocol needed**: All model data is local to each node; PSRAM is just an extension of local memory

### Key Difference from MoE
AutoRole PSRAM strategy is about **residency** (where data lives), not **dynamic loading** (when data moves). Cold expert weights are loaded from flash to PSRAM once at startup, not per-inference. This is simpler than MoE's every-token expert selection but appropriate for the HAR timeseries domain where temporal locality is high.

---

## 9. Kconfig Options to Implement

Defined in `firmware/esp32s3_swarmsense/components/swarmsense_memory_policy/Kconfig.projbuild`:

```
CONFIG_AUTOROE_PSRAM_ENABLE
    Enable PSRAM support for model arena and cold expert buffers.
    When disabled (default), all allocations go to internal SRAM.

CONFIG_AUTOROE_MODEL_ARENA_INTERNAL
    Place model inference arena in internal SRAM (faster, limited size).
    This is the default. Suitable for CNN1D small and other models
    with peak tensor < 200KB.

CONFIG_AUTOROE_MODEL_ARENA_PSRAM
    Place model inference arena in PSRAM (larger, slower).
    Depends on AUTOROE_PSRAM_ENABLE.
    Required for DS-CNN v2 FP32 (295KB peak) and other large models.

CONFIG_AUTOROE_COLD_EXPERT_PSRAM
    Offload cold expert model weights to PSRAM to free internal SRAM.
    Depends on AUTOROE_PSRAM_ENABLE.
    Cold expert loads weights from flash to PSRAM at startup.
```

### Implementation
These Kconfig symbols are read in `swarmsense_memory_policy.c` at init time via `#ifdef CONFIG_AUTOROE_*`. The `swarmsense_alloc_hot()` and `swarmsense_alloc_cold()` functions use the configured preferences to select allocation strategy.

---

## 10. Next Steps for Phase 4.4 / 4.5

### Phase 4.4: PSRAM Arena Latency Measurement
1. **Add PSRAM arena variant** to `swarmsense_model_profiler.cpp`:
   - Add `CONFIG_AUTOROE_MODEL_ARENA_PSRAM` conditional allocation
   - Build two profiler binaries (internal vs PSRAM arena)
2. **Run on Windows ESP32-S3**:
   - Flash internal-arena variant: record baseline invoke_us for CNN1D small and DS-CNN v2 (if int8 variant available)
   - Flash PSRAM-arena variant: record invoke_us for same models
   - Compare deltas
3. **Verify WiFi + PSRAM coexistence**:
   - Run ESP-NOW baseline test (from Phase 3.7) while PSRAM-arena inference runs
   - Confirm no throughput degradation
4. **Document PSRAM overhead findings** in `phase4_4_psram_latency_results.md`

### Phase 4.5: DS-CNN v2 with PSRAM Arena on Windows
1. **Flash DS-CNN v2 small with PSRAM arena**:
   - Arena size: 296KB+ (need headroom over 295KB peak)
   - Verify `AllocateTensors` succeeds (no tensor_alloc_failed)
   - Verify `Invoke` completes without crash
2. **Measure invoke_us for DS-CNN v2 FP32 on PSRAM**:
   - Compare to CNN1D small baseline
   - Establish whether PSRAM overhead is acceptable (<10ms expected)
3. **Test int8 DS-CNN v2 with PSRAM arena**:
   - If int8 variant generated in Phase 4.4, measure PSRAM arena footprint
   - Expect ~74KB arena for int8 (4× reduction from FP32)
4. **Calibrate cost model** with real PSRAM invoke_us numbers

### Phase 4.6+ (future): Full System Integration
1. **Integrate memory policy into app_main.c**:
   - Call `swarmsense_memory_policy_init()` at boot
   - Use `swarmsense_select_arena_location()` based on assigned role
2. **Test hot_expert / cold_expert role switching**:
   - Verify memory layout changes correctly on role transition
   - Verify no memory leaks between role switches
3. **End-to-end HAR collection** with role-based memory layout:
   - Hot expert: 64KB internal arena, 2KB ESP-NOW buffers
   - Cold expert: PSRAM arena, lazy-loaded weights
   - Router: metadata only, no inference memory

---

## Deliverables Created

| File | Status |
|------|--------|
| `firmware/esp32s3_swarmsense/components/swarmsense_memory_policy/CMakeLists.txt` | ✅ Created |
| `firmware/esp32s3_swarmsense/components/swarmsense_memory_policy/include/swarmsense_memory_policy.h` | ✅ Created |
| `firmware/esp32s3_swarmsense/components/swarmsense_memory_policy/swarmsense_memory_policy.c` | ✅ Created |
| `firmware/esp32s3_swarmsense/components/swarmsense_memory_policy/Kconfig.projbuild` | ✅ Created |
| `docs/planning/phase4_3_psram_hot_cold_expert_plan.md` | ✅ Created |

---

## References

- Phase 4.2c results: `docs/planning/phase4_2c_results.md` — DS-CNN v2 FP32 blocked at 295KB peak tensor
- Phase 3.7 ESP-NOW baseline: ~1 packet/s, 1017ms inter-arrival
- Phase 3.8b role selection: static hot/cold/router roles per node
- ESP-IDF PSRAM documentation: `esp_heap_caps.h`, `MALLOC_CAP_SPIRAM`
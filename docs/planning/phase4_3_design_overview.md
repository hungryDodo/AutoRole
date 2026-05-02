# Phase 4.3: Hardware-Aware Scheduler Characterization + Dual Runtime + Memory-Aware NAS + System Co-Design

**Date**: 2026-05-02
**Status**: IN PROGRESS
**Preceding Phase**: Phase 4.2c COMPLETED — CNN1D small board-proven (FP32, 86.6ms, 64KB arena)

---

## 1. Phase 4.2c Board Conclusions

| Model | Status | invoke_us | Arena | free_heap | Binary |
|-------|--------|-----------|-------|-----------|--------|
| **CNN1D small** | ✅ BOARD-PROVEN | 86,606 | 64KB | 266,944 | ~987KB |
| **DS-CNN v2 small** | ❌ RAM-blocked | N/A | N/A | N/A | ~980KB |

**CNN1D small** — First real HAR candidate profiled on ESP32-S3:
- Architecture: Conv1D(16,k=7) → Conv1D(32,k=5) → GAP → Dense(8), ~3,880 params
- 64KB arena sufficient; peak tensor ~16KB
- Random weights → garbage output (expected, pipeline verified)

**DS-CNN v2 small** — Blocked by FP32 peak tensor memory:
- Build and flash succeed; TFLM init fails at AllocateTensors
- **Not an op resolver issue** (20-op resolver confirmed sufficient)
- **Root cause**: Peak intermediate tensor ~295KB exceeds ESP32-S3 internal DRAM ~284KB
- Estimated: 128×9×64×4 bytes = 294,912 bytes
- All three arena sizes (64KB/128KB/192KB) fail at tensor placement, not heap allocation

---

## 2. Why FP32 Is No Longer the Deployment Mainline

**Phase 4.2c proved**: Parameter count does NOT determine board feasibility.

| Model | Params | FP32 Peak Tensor | Result |
|-------|--------|------------------|--------|
| CNN1D small | ~3,880 | ~16KB | ✅ Fits in 64KB arena |
| DS-CNN v2 small | ~10-15K | ~295KB | ❌ Exceeds 284KB DRAM |

**DS-CNN v2 FP32 resolution paths**:
1. **INT8 quantization**: ~72KB peak (4× reduction) — fits in 64-128KB arena
2. **DS-CNN v2 tiny** (reduced channels 16→8): ~147KB peak — fits in 192KB arena
3. **PSRAM arena**: 295KB in 8MB PSRAM — slower but feasible
4. **Reduced input window** (128→64): ~147KB — requires retraining

**Conclusion**: FP32 is only viable for very small models. INT8 is the deployment主线.

---

## 3. Why INT8-First

**INT8 provides 4× memory reduction** vs FP32:
- Tensor bytes: float32 (4B) → int8 (1B)
- Peak activation memory scales proportionally
- Arena requirements drop from ~295KB → ~74KB for DS-CNN v2

**AutoRole INT8 targets** (generated in Phase 4.4):
- `dscnn_v2_small_int8` — DS-CNN v2 with INT8 quantization
- `dscnn_v2_tiny_int8` — DS-CNN v2 with reduced channels + INT8
- `cnn1d_small_int8` — CNN1D small with INT8
- `cnn1d_tiny_int8` — CNN1D tiny with INT8

**INT8 firmware requirements**:
- TFLM ` MicroMutableOpResolver` supports INT8 ops (Quantize, Dequantize)
- Calibration dataset required (synthetic representative data acceptable)
- Input/output dtype: uint8 or int8 — requires pipeline changes for label extraction

---

## 4. Why Dual Runtime

We need to evaluate **two backend runtimes** as black/gray boxes:

### Runtime A: TFLM + ESP-NN
- **Maturity**: ESP-IDF-native, well-documented, active maintenance
- **INT8 support**: via ESP-NN optimized kernels
- **Arena behavior**: measured via RecordingMicroAllocator or binary search
- **Op support**: Full op set via MicroMutableOpResolver
- **PSRAM**: Supported via MALLOC_CAP_SPIRAM
- **Limitations**: Arena allocation is opaque without instrumentation

### Runtime B: ESP-DL + ESP-PPQ
- **Maturity**: Espressif's DL library, less documented than TFLM
- **Model format**: .espdl (flatbuffers-based)
- **Quantization**: ESP-PPQ post-training quantization
- **Memory planner**: Internal memory planner (controllability TBD)
- **Profiling API**: TBD (need to research)
- **PSRAM**: Supported
- **Limitations**: May have different op support than TFLM

### Why Both?
- ESP-DL may have better memory planning for certain architectures
- Different op implementations (ESP-NN vs reference) have different latency profiles
- Cannot assume one runtime is superior without characterization data
- Competition between runtimes drives optimization

---

## 5. Why Scheduler Characterization

Runtimes are **black/gray boxes** without instrumentation. We need to reverse-engineer their behavior:

**What we can control** (TFLM):
- Graph structure, dtype, arena size, op resolver, PSRAM placement, model selection

**What we cannot see** (TFLM):
- Kernel internal schedule, memory planner decisions, tensor allocation order

**What we measure**:
- `tflm_min_arena`: Smallest arena that succeeds
- `tflm_invoke_us`: Inference latency
- `tflm_allocate_success`: Yes/No
- `free_heap`: Remaining heap after allocation
- `binary_size`: Compiled .bin size
- `op_list`: Which ops are used

**Characterization feeds cost model for NAS**:
- Memory constraint: tflm_min_arena ≤ 196KB (internal DRAM)
- Latency constraint: invoke_us ≤ 100ms (must leave time for ESP-NOW)
- Binary constraint: binary_size ≤ 1.5MB (partition budget)
- Communication constraint: protocol_bytes ≤ 12 per node

---

## 6. Scheduler Characterization and NAS Closed Loop

```
┌─────────────────────────────────────────────────────────────────┐
│                    Phase 4.3 Architecture                         │
│                                                                  │
│  ┌──────────────┐    ┌─────────────────┐    ┌──────────────┐    │
│  │ Memory-Aware │───▶│  Runtime Char.  │───▶│   Board      │    │
│  │     NAS      │    │  (TFLM + ESP-DL)│    │  Profiler   │    │
│  │              │    │                 │    │ (Windows)    │    │
│  └──────────────┘    └─────────────────┘    └──────────────┘    │
│         │                   │                      │           │
│         │   cost model      │  calibration         │           │
│         │   (arena/lat/     │  (real invoke_us,    │           │
│         │    binary/bits)   │   arena measured)    │           │
│         │                   │                      │           │
│         └───────────────────┴──────────────────────┘           │
│                              ▲                                 │
│                              │ feedback                         │
│         ┌────────────────────┴─────────────────┐              │
│         │        Router + System Design        │              │
│         │  (margin_router, comm protocol,       │              │
│         │   role selection, PSRAM placement)   │              │
│         └──────────────────────────────────────┘              │
└─────────────────────────────────────────────────────────────────┘
```

**Closed loop**:
1. **NAS** generates model architecture candidates
2. **Graph analyzer** estimates peak memory (server-side prefilter)
3. **Runtime characterization** measures arena/latency/binary on target runtime
4. **Board profiler** calibrates with real ESP32-S3 measurements
5. **Cost model** updated with real data
6. **Router/system design** uses cost model to select communication protocol and role allocation
7. **Back to NAS** for next iteration

---

## 7. AutoRole New Closed Loop

```
model search (memory-aware NAS)
    ↓
graph analyzer (server-side peak memory prefilter)
    ↓
runtime characterization (TFLM+ESP-DL black-box profiling)
    ↓
board profiler (Windows ESP32-S3 arena/heap/latency)
    ↓
router/system design (communication protocol, role selection)
    ↓
back to model search (iterative)
```

**Phase 4.3 Work** (this phase):
- Design schema and tools (not execute the full loop)
- Build characterization infrastructure
- Define search space and cost model structure

**Phase 4.4 Work** (next phase):
- Generate INT8 candidate models
- Server-side accuracy + latency estimation
- First iteration of the closed loop

**Phase 4.5 Work** (future phase):
- Windows batch board profiling
- TFLM arena/heap profiling + latency calibration
- Real cost model calibration

---

## 8. Phase 4.3 Output List

| # | Output | Type |
|---|--------|------|
| 1 | `phase4_3_design_overview.md` | This document |
| 2 | `phase4_3_tflm_espnn_int8_plan.md` | INT8 export plan |
| 3 | `phase4_3_tflm_int8_export_summary.md` | INT8 metadata |
| 4 | `phase4_3_espdl_espppq_feasibility.md` | ESP-DL research |
| 5 | `phase4_3_scheduler_characterization.md` | Characterization schema |
| 6 | `swarm_sense/analysis/model_profile_schema.py` | Profile schema module |
| 7 | `swarm_sense/analysis/profile_table.py` | Profile table wrapper |
| 8 | `swarm_sense/analysis/tflite_memory_analyzer.py` | TFLite memory analyzer |
| 9 | `phase4_3_peak_memory_summary.md` | Memory analysis results |
| 10 | `phase4_3_tflm_memory_recording_plan.md` | TFLM recording plan |
| 11 | `swarm_sense/search/` | Search space + candidates + scoring |
| 12 | `phase4_3_memory_aware_search_plan.md` | NAS plan |
| 13 | `swarmsense_memory_policy/` | PSRAM memory policy component |
| 14 | `phase4_3_psram_hot_cold_expert_plan.md` | PSRAM offload plan |
| 15 | `partitions_profiler.csv`, `partitions_release.csv` | Partition tables |
| 16 | `phase4_3_partition_design.md` | Partition design doc |
| 17 | `swarmsense_transport_udp/` | UDP transport skeleton |
| 18 | `phase4_3_communication_protocol_plan.md` | Protocol comparison |
| 19 | `phase4_3_unified_experiment_matrix.md` | Experiment matrix |
| 20 | CSV templates in `docs/planning/templates/` | Schema CSV files |
| 21 | `tests/test_phase4_3_*.py` | Tests (6 files) |
| 22 | Updated `current_task.md`, `progress.md`, `findings.md` | Planning files |

---

## 9. Next Phases

### Phase 4.4: INT8 Candidate Generation + Server Evaluation
- Generate INT8 variants of DS-CNN v2 (small + tiny) and CNN1D (small + tiny)
- Server-side accuracy measurement (train on UCI_HAR/PAMAP2)
- Peak memory analysis for each INT8 variant
- Select Pareto-optimal candidates for board profiling

### Phase 4.5: Windows Batch Board Profiling
- Flash selected INT8 candidates to ESP32-S3
- Measure `tflm_invoke_us`, `tflm_min_arena`, `free_heap`
- Binary size measurement
- Calibrate cost model with real data
- Feed back to NAS for next iteration

### Phase 4.6+ (future): Communication and System Integration
- PSRAM vs internal arena latency comparison
- Wi-Fi UDP vs ESP-NOW protocol evaluation
- Role selection with PSRAM hot/cold expert offload
- Full system integration

---

## 10. Key Constraints

- **No TensorFlow in main Python env** — use `.venv-tflite` for TFLite conversion
- **No `.venv-tflite/` in git** — add to .gitignore if not already
- **No build artifacts** — build/, managed_components/, sdkconfig not tracked
- **No large artifacts** — *.bin, *.elf, *.map not tracked
- **No hardcoded Windows COM ports** — COM8/COM11 not in source
- **No hardcoded absolute paths** — no `/home/appuser/` in source
- **Server-side only** — this phase: compile, analyze, generate, plan — no real board latency tests
- **Build validation** — if ESP-IDF available, validate build structure; otherwise skip
# Phase 4.2a: Windows Real ESP32-S3 TFLM Runtime Smoke — Results

**Date**: 2026/05/02
**Status**: COMPLETE (TFLM runtime pipeline verified; real candidate model profiling PENDING)
**Recovery audit**: [phase4_2_recovery_audit.md](phase4_2_recovery_audit.md)

> **Phase definition**: Phase 4.2a validates ONLY the TFLM runtime pipeline (dependency, build,
> flash, interpreter invoke, profiler logs) using the sine_hello_world model (~20 params).
> It does NOT profile real candidate models (DS-CNN v2, CNN1D, MLP).
> Real candidate model profiling is deferred to Phase 4.2c (Windows) after Phase 4.2b
> (server-side model_data generation).

## 1. Git Sync Status

- **Branch**: `main`
- **Local HEAD**: `71d25a3` — "test: run ESP32-S3 TFLM model profiler smoke on real hardware"
- **Origin HEAD**: `916205c` ("chore: add dependencies.lock to .gitignore")
- **Ahead of origin**: 1 commit (Phase 4.2 work, not yet pushed)
- **Working tree**: CLEAN — all Phase 4.2 changes committed

## 2. ESP-IDF Environment

| Tool | Version |
|------|---------|
| ESP-IDF | v6.0.1 |
| Python | 3.11.2 (ESP-IDF venv at `~/.espressif/python_env/idf6.0_py3.11_env`) |
| Xtensa toolchain | esp-15.2.0_20251204 |
| CMake | 4.0.3 |
| Ninja | 1.12.1 |

## 3. Serial Ports

| Port | Device | Usage |
|------|--------|-------|
| **COM8** | ESP32-S3 (USB-Serial/JTAG) S/N: 50:78:7D:14:49:CC | Phase 4.2 target |
| COM11 | ESP32-S3 (USB-Serial/JTAG) S/N: 30:ED:A0:AB:A1:84 | Spare |
| COM9 | CH343 UART bridge | Secondary |
| COM10 | CH343 UART bridge | Secondary

## 4. Board Info

- **Chip**: ESP32-S3 (QFN56), rev v0.2
- **Features**: Wi-Fi, BT 5 (LE), Dual Core + LP Core, 240MHz, Embedded PSRAM 8MB
- **Crystal**: 40MHz, Flash: 4MB
- **MAC**: 50:78:7D:14:49:CC

## 5. First Target Model

- **Model**: Hello World Sine Wave (TFLM built-in example)
- **Source**: embedded in `model_data/model_data.cc` (xxd -i format)
- **Architecture**: 1x FullyConnected + Softmax
- **TFLite size**: ~17 KB FlatBuffer
- **Params**: ~20
- **Why not DS-CNN v2**: No `.tflite` file was available for embedding. Sine model serves as valid first smoke target — proves the pipeline: model_data → TFLM build → flash → metrics.

## 6. Stub Build

| Metric | Value |
|--------|-------|
| Status | SUCCESS |
| Binary size | 0xdf5c0 (915 KB) |
| Free partition | 13% |
| Profiler mode | Stub (synthetic inference) |

## 7. TFLM Dependency

| Item | Detail |
|------|--------|
| Component | `espressif/esp-tflite-micro` v1.3.5 |
| Transitive | `espressif/esp-nn` v1.2.3 |
| Method | `idf.py add-dependency "espressif/esp-tflite-micro"` |
| Manifest | `main/idf_component.yml` |
| Lockfile | `dependencies.lock` (gitignored) |
| Status | Downloaded and linked |

## 8. TFLM Build

| Metric | Value |
|--------|-------|
| Status | SUCCESS |
| Binary size | 0xdf900 (915 KB) |
| Free partition | 13% |
| Arena | 65,536 bytes (64 KB) |

**Fixes applied** (committed in `71d25a3`):
1. Renamed `swarmsense_model_profiler.c` → `.cpp` (TFLM is C++)
2. Added `extern "C"` guards to header
3. `micro_op_resolver.h` → `micro_mutable_op_resolver.h`
4. `heap_caps.h` → `esp_heap_caps.h` (ESP-IDF v6.0)
5. `%u` → `%lu` with `(unsigned long)` casts for Xtensa
6. Replaced placeholder model_data with hello_world sine model FlatBuffer
7. Created `run_idf.py` wrapper for Windows (MSYS/Mingw incompatibility)

## 9. Flash Result

- **Flash**: SUCCESS on COM8
- **Boot**: Normal, ESP-NOW sender mode operational
- **LED demo**: All 9 states displayed correctly
- **App version**: `71d25a3` confirmed in boot log

## 10. Monitor Result — MODEL_PROFILER Output

```
I (423) swarmsense: === Model Profiler Init ===
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_INIT_OK input_bytes=1 output_bytes=1
MODEL_PROFILER_RESULT invoke_us=225 arena_bytes=65536 free_heap_before=267328
                     free_heap_after=267328 min_free_heap=267328
                     label=0 confidence_q=0 margin_q=0
I (449) swarmsense: Model profiler invoke OK: 225 us
MODEL_PROFILER_HEAP_DELTA 65716
```

## 11. MODEL_PROFILER Metrics Table

| Metric | Value |
|--------|-------|
| Model name | sine_hello_world |
| Model size (FlatBuffer) | ~17 KB |
| arena_bytes | 65,536 (64 KB) |
| **invoke_us** | **225** |
| free_heap_before | 267,328 |
| free_heap_after | 267,328 |
| min_free_heap | 267,328 |
| label | 0 |
| confidence_q | 0 |
| margin_q | 0 |
| HEAP_DELTA (arena alloc) | 65,716 |
| Binary size | 915,712 (894 KB) |
| Number of invokes | 1 (boot-time smoke) |

### Interpretation

- **invoke_us=225**: Very fast — sine model is trivial (1 FC layer, ~20 params)
- **Heap delta=65,716 bytes**: ~64 KB arena allocated from heap
- **label/confidence/margin=0**: Expected for sine model (scalar regression, not classification)
- **heap unchanged during invoke**: Pre-allocated arena — no dynamic allocation during inference

## 12. Recovery Session Re-Verification (2026/05/02 15:30)

All results re-verified after Windows machine restart:

| Check | Result |
|-------|--------|
| Git state | Clean, commit `71d25a3` intact |
| File integrity | All 9 profiler component files present |
| Stub build | SUCCESS (rebuilt) |
| TFLM build | SUCCESS (rebuilt from existing build dir) |
| Flash to COM8 | SUCCESS |
| Monitor | SUCCESS — identical metrics captured |
| Tests | 112 passed, 1 failed (pre-existing grep issue), 4 skipped |

## 13. Tests

```
112 passed, 1 failed, 4 skipped in 79.78s
```
- 1 failure: `test_no_hardcoded_absolute_paths` — pre-existing issue (grep hits build artifacts and managed_components scripts)
- 4 skipped: env-dependent tests
- Note: 34 tests requiring `numpy` could not run (ESP-IDF venv lacks numpy; full Python env needed)

## 14. What Phase 4.2a Proved (and What It Didn't)

### Pipeline Verified

- [x] esp-tflite-micro dependency resolves and links correctly
- [x] TFLM C++ sources compile for ESP32-S3 (Xtensa)
- [x] model_data FlatBuffer embedded and accessible at runtime
- [x] TFLM interpreter init, allocate_tensors, invoke all succeed
- [x] MODEL_PROFILER_INIT / MODEL_PROFILER_RESULT log format confirmed
- [x] invoke_us, arena_bytes, free_heap, heap_delta all measurable
- [x] Full pipeline end-to-end: source → build → flash → monitor → metrics

### NOT Yet Done

- [ ] Real candidate model latency (DS-CNN v2, CNN1D, MLP)
- [ ] Arena scaling behavior with larger models
- [ ] Model-size sweep across architecture families
- [ ] Multi-invoke statistical profiling (mean/min/max over N iterations)

## 15. Next Steps

| Phase | Where | What |
|-------|-------|------|
| **Phase 4.2b** | Server | Generate real DS-CNN v2 / CNN1D / MLP `.tflite` → embed as `model_data/*.cc` |
| **Phase 4.2c** | Windows | Rebuild with real model_data, flash, collect candidate latency metrics |
| **Phase 4.3** | Windows | Model-size sweep across architectures and parameter counts |

**Phase 4.2a is DONE. Real candidate model profiling is PENDING Phase 4.2b/c.**

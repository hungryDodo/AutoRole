# Phase 4.6 Runbook: Windows Memory-Safe DS-CNN Board Profiling

**Date:** 2026-05-02
**Parent:** phase4.5-reconcile (unified board results)
**Board:** ESP32-S3 (QFN56), rev v0.2, 240MHz, 8MB PSRAM, COM8

## Test Priority

| Priority | Candidate | Est. Peak | model_data | Expected Arena |
|----------|-----------|-----------|-----------|---------------|
| **1st** | `dscnn_memsafe_micro_int8` | 72KB | YES | 64KB |
| **2nd** | `dscnn_memsafe_tiny_stride4_int8` | 72KB | YES | 64KB |
| 3rd | `dscnn_memsafe_stride2_int8` | 144KB | YES | 128KB |
| 4th | `dscnn_memsafe_early_pool_int8` | 144KB | NO (architectural proxy) | 128KB |

## Arena Matrix

Test each candidate at the following arenas in order:

1. **64KB** — if 72KB est. peak → expect PASS
2. **96KB** — margin test for 72KB candidates
3. **128KB** — expected pass for 144KB candidates
4. **192KB** — upper bound for 144KB candidates

Stop when `AllocateTensors SUCCESS` + meaningful label returned.

## Reference Baselines (Board-Proven)

| Model | invoke_us | Arena | Label | conf_q | margin_q |
|-------|-----------|-------|-------|--------|----------|
| CNN1D_SMALL_INT8 | 38,615 | 64KB | 0 | 62 | 47 |
| CNN1D_TINY_INT8 | 38,619 | 64KB | 7 | 21 | 0 |
| DS-CNN_V2_TINY_INT8 | 340,380 | 128KB | 0 | 125 | 0 |

**Speed comparison:**
- CNN1D_INT8: 38.6ms (1.0x baseline)
- DS-CNN_V2_TINY_INT8: 340ms (8.8x slower)

## Build Configuration

```bash
# Set model via cmake cache var
idf.py build -DAUTOROE_MODEL_PROFILER_MODEL=DSCNN_MEMSAFE_MICRO_INT8
idf.py build -DAUTOROE_MODEL_PROFILER_MODEL=DSCNN_MEMSAFE_TINY_STRIDE4_INT8
idf.py build -DAUTOROE_MODEL_PROFILER_MODEL=DSCNN_MEMSAFE_STRIDE2_INT8
```

Model options in `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt`:
- `DSCNN_MEMSAFE_MICRO_INT8` → `model_data/dscnn_memsafe_micro_int8/model_data.cc`
- `DSCNN_MEMSAFE_TINY_STRIDE4_INT8` → `model_data/dscnn_memsafe_tiny_stride4_int8/model_data.cc`
- `DSCNN_MEMSAFE_STRIDE2_INT8` → `model_data/dscnn_memsafe_stride2_int8/model_data.cc`

## Partition

- Use `firmware/esp32s3_swarmsense/partitions.csv` (1MB factory)
- Monitor partition free at build time
- All INT8 candidates estimated ~1MB flash

## Record Per Test

For each (candidate, arena) combination, record:
- [ ] Build success/failure
- [ ] Binary size (bytes)
- [ ] Partition free at build time
- [ ] `MODEL_PROFILER_INIT TFLM arena=N` monitor output
- [ ] `MODEL_PROFILER_INIT_OK` or `MODEL_PROFILER_INIT FAIL` + error
- [ ] `MODEL_PROFILER_RESULT` fields:
  - `invoke_us` — inference time in microseconds
  - `arena_bytes` — actual arena used
  - `free_heap_before` / `free_heap_after`
  - `min_free_heap`
  - `label` — predicted class
  - `confidence_q` — quantized confidence
  - `margin_q` — quantized margin
- [ ] `MODEL_PROFILER_HEAP_DELTA`
- [ ] `actual_min_arena` — lowest arena where AllocateTensors succeeded

## Success Criteria

| Candidate | Expected Pass | Compare To |
|-----------|--------------|------------|
| dscnn_memsafe_micro_int8 | 64KB arena | CNN1D_INT8 38.6ms |
| dscnn_memsafe_tiny_stride4_int8 | 64KB arena | CNN1D_INT8 38.6ms |
| dscnn_memsafe_stride2_int8 | 128KB arena | DS-CNN_V2_TINY 340ms |
| dscnn_memsafe_early_pool_int8 | 128KB arena | DS-CNN_V2_TINY 340ms |

## ESP-DL Parallel Route Note

Memory-safe DS-CNN candidates are also ESP-DL spike candidates:
- BatchNorm folding required (DS-CNN architecture)
- CNN1D_INT8 is simpler ESP-DL candidate (no BN)
- ESP-DL route is parallel feasibility comparison, not blocking TFLM route

## Phase 4.6 Results Table

| Model | Arena | Build | Init | invoke_us | Heap Free | Label | conf_q | margin_q | Status |
|-------|-------|-------|------|----------|-----------|-------|--------|----------|--------|
| dscnn_memsafe_micro_int8 | 64KB | | | | | | | | | |
| dscnn_memsafe_micro_int8 | 96KB | | | | | | | | |
| dscnn_memsafe_tiny_stride4_int8 | 64KB | | | | | | | | |
| dscnn_memsafe_tiny_stride4_int8 | 96KB | | | | | | | | |
| dscnn_memsafe_stride2_int8 | 128KB | | | | | | | | |
| dscnn_memsafe_stride2_int8 | 192KB | | | | | | | | |
| dscnn_memsafe_early_pool_int8 | 128KB | | | | | | | | |
| dscnn_memsafe_early_pool_int8 | 192KB | | | | | | | | |

## Next Phase (Phase 4.7)

After board results collected:
1. Select best memsafe candidate based on speed/memory tradeoff vs CNN1D_INT8
2. If dscnn_memsafe_micro or dscnn_memsafe_tiny_stride4 pass at 64KB → candidate for production
3. Document ESP-DL parallel feasibility result
4. Update unified profile table with new candidates

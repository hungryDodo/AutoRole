# Phase 4.2c Windows Runbook: Real HAR Model Board Profiling

**Date**: 2026-05-02
**Purpose**: Flash and measure real DS-CNN v2 and CNN1D models on ESP32-S3 hardware
**Related**: [Phase 4.2b results](phase4_2b_results.md), [Phase 4.2a results](phase4_2_results.md)

---

## Prerequisites

1. ESP-IDF v6.0.1 activated (`%IDF_PATH%\export.ps1`)
2. `run_idf.py` wrapper if MSYS env vars interfere
3. ESP32-S3 board connected to COM8 (or adjust `-p` port)
4. Git repo pulled to latest main (`352d1b2` or later)

---

## Step 1: Pull Latest and Create Working Branch

```powershell
cd AutoRole
git checkout main
git pull origin main
git checkout -b phase4.2c-real-profiling
```

---

## Step 2: Verify Real Model Data Is Present

```powershell
dir firmware\esp32s3_swarmsense\components\swarmsense_model_profiler\model_data\
# Must show: dscnn_v2_small\  cnn1d_small\  (and old sine root files)
```

Each subdirectory should contain:
- `model_data.cc` (~105KB for dscnn_v2_small, ~122KB for cnn1d_small)
- `model_data.h`
- `metadata.json`

---

## Step 3: Build DS-CNN v2 Small (Default Target)

```powershell
cd firmware\esp32s3_swarmsense

# Configure: TFLM enabled, model=DSCNN_V2_SMALL, arena=65536
idf.py reconfigure

# Build
idf.py build

# Flash
idf.py -p COM8 flash

# Monitor — capture MODEL_PROFILER_INIT and MODEL_PROFILER_RESULT lines
idf.py -p COM8 monitor
```

---

## Step 4: Expected DS-CNN v2 Small Output

```
MODEL_PROFILER_INIT model=ds_cnn arena=65536
MODEL_PROFILER_RESULT invoke_us=XXXX arena_bytes=65536 free_heap_before=XXXX free_heap_after=XXXX label=X confidence=0.XXXX margin=0.XXX
```

**Record these metrics:**
- `invoke_us` — inference latency in microseconds
- `arena_bytes` — arena actually used
- `free_heap_before` / `free_heap_after`
- `label`, `confidence`, `margin`

---

## Step 5: Build CNN1D Small

```powershell
# Change model selection
idf.py reconfigure
# Menuconfig: Swarmsense Model Profiler → Model: CNN1D_SMALL

idf.py build
idf.py -p COM8 flash
idf.py -p COM8 monitor
```

Expected output same format with `model=cnn1d`.

**Record same metrics.**

---

## Step 6: Build SINE (Sanity Baseline)

```powershell
idf.py reconfigure
# Menuconfig: Swarmsense Model Profiler → Model: SINE

idf.py build
idf.py -p COM8 flash
idf.py -p COM8 monitor
```

Expected: invoke_us ~225 us (from Phase 4.2a). Use this to verify your setup is consistent.

---

## Build Commands by Model

| Model | CMake Variable | Kconfig Option |
|-------|----------------|---------------|
| DS-CNN v2 small (default) | `-DAUTOROE_MODEL_PROFILER_MODEL=DSCNN_V2_SMALL` | `CONFIG_AUTOROE_MODEL_PROFILER_MODEL=DSCNN_V2_SMALL` |
| CNN1D small | `-DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL` | `CONFIG_AUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL` |
| Sine (sanity) | `-DAUTOROE_MODEL_PROFILER_MODEL=SINE` | `CONFIG_AUTOROE_MODEL_PROFILER_MODEL=SINE` |

---

## Metrics to Record

For each model, create a row in `phase4_2c_results.csv`:

| model_name | architecture | invoke_us | arena_bytes | free_heap_before | free_heap_after | binary_size_kb | label | confidence | margin |
|-----------|-------------|-----------|-------------|------------------|-----------------|----------------|-------|------------|--------|
| dscnn_v2_small | ds_cnn_v2 | ? | 65536 | ? | ? | ? | ? | ? | ? |
| cnn1d_small | cnn1d | ? | 65536 | ? | ? | ? | ? | ? | ? |
| sine_hello_world | fc | ~225 | 65536 | ? | ? | ? | ? | ? | ? |

Binary size: `dir build\*.elf` then calculate (ELF file / 1024)

---

## If Build Fails

1. **Missing model_data.cc**: Check `model_data/` subdirectory exists and contains files. If `idf.py add-dependency esp-tflite-micro` hasn't been run, do that first.

2. **TFLM header errors**: Ensure esp-tflite-micro is installed:
   ```powershell
   idf.py add-dependency esp-tflite-micro
   ```

3. **Heap exhaustion**: Reduce arena size to 32768 or 16384.

4. **Stub fallback**: Build with `AUTOROE_MODEL_PROFILER_MODEL=SINE` to verify basic compilation.

---

## What NOT to Commit

Never commit these artifacts:
- `build/` directory
- `sdkconfig`
- `managed_components/`
- `*.bin`, `*.elf`, `*.map` files
- Raw serial logs

---

## After Board Session

1. Save serial monitor output to `docs/planning/phase4_2c_board_results.md`
2. Commit any documentation changes
3. Push results: `git push origin phase4.2c-real-profiling`
4. Open PR to main with profiling results

---

## Next: Phase 4.3 Scale Sweep

Once Phase 4.2c board profiling is done for dscnn_v2_small and cnn1d_small, Phase 4.3 will sweep:
- dscnn_v2_tiny, cnn1d_tiny (smaller variants)
- mlp_tiny (MLP sanity baseline)
- Binary size vs. latency tradeoff analysis
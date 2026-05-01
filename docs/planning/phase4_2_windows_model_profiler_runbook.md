# Phase 4.2 Runbook: Windows ESP32-S3 Model Profiler Board Test

Date: 2026-05-01

## Prerequisites

1. Windows machine with ESP-IDF v6.0.1 installed
2. Two ESP32-S3 DevKitC boards
3. GitHub repo cloned, branch with Phase 4.1 commits pulled
4. USB cables, COM port access

## Step 1: Pull Latest

```powershell
cd SwarmSense
git pull origin main
```

## Step 2: Activate ESP-IDF

```powershell
.\export.ps1
# or: C:\Espressif\frameworks\esp-idf-v6.0.1\export.ps1
idf.py --version  # verify
```

## Step 3: Fetch TFLM Dependencies

```powershell
cd firmware/esp32s3_swarmsense
idf.py add-dependency esp-tflite-micro
idf.py add-dependency esp-nn
idf.py reconfigure
```

If add-dependency fails, try manual:
```powershell
# Clone esp-tflite-micro to components/
cd components
git clone https://github.com/espressif/esp-tflite-micro.git
git clone https://github.com/espressif/esp-nn.git
cd ..
idf.py reconfigure
```

## Step 4: Build Profiler Firmware (Stub)

```powershell
cd firmware/esp32s3_swarmsense
idf.py -B build_profiler_stub set-target esp32s3
idf.py -B build_profiler_stub -DAUTOROE_NODE_ROLE=SENDER -DAUTOROE_MODEL_PROFILER_ENABLE=y -DAUTOROE_MODEL_PROFILER_USE_TFLM=n build
```

Expected: Build succeeds, binary ~800KB

## Step 5: Build Profiler Firmware (TFLM)

```powershell
idf.py -B build_profiler_tflm -DAUTOROE_NODE_ROLE=SENDER -DAUTOROE_MODEL_PROFILER_ENABLE=y -DAUTOROE_MODEL_PROFILER_USE_TFLM=y build
```

Expected: Build succeeds (TFLM + esp-nn linked)
Expected binary: ~1.2-1.5MB (includes TFLM runtime)

If build fails:
- Arena too small → increase CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES
- Unsupported op → check TFLM ops supported by esp-tflite-micro
- Missing header → verify esp-tflite-micro fetched correctly

## Step 6: Flash and Monitor

```powershell
# Board on COM8
idf.py -B build_profiler_tflm -p COM8 flash
idf.py -B build_profiler_tflm -p COM8 monitor
```

Expected UART output:
```
model_profiler_init (USE_TFLM=y)
TFLM init OK, arena=65536 bytes
MODEL_PROFILER_INIT,status=OK,arena=65536
...
MODEL_PROFILER_INVOKE us=1234 label=3 conf=0.751 margin=0.234
...
```

## Step 7: Collect Metrics

CSV columns to capture:
- `MODEL_PROFILER_INVOKE,invoke_us,label,confidence,margin,free_heap_before,free_heap_after`
- `MODEL_PROFILER_RESULT,label,confidence,margin`
- `PHASE_BEGIN/END,INFER,...` from swarmsense_profiler GPIO markers

Parse with Phase 3.7 parser script adapted for MODEL_PROFILER format.

## Metrics to Report

| Metric | Expected CNN1D | Expected MLP | Notes |
|--------|---------------|-------------|-------|
| invoke_us | 300-1000µs | 1000-5000µs | depends on arena/cache |
| arena_bytes | 32-64KB | 128-256KB | CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES |
| free_heap_after | >20KB | >20KB | must not OOM |
| label | 0-7 | 0-7 | random (random weights) |
| binary size | ~1.2MB | ~1.4MB | TFLM + model |

## Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| Arena allocation failed | Arena too small | Increase ARENA_BYTES to 128KB or 256KB |
| Build fails with missing tensorflow/lite/... | esp-tflite-micro not fetched | Re-run idf.py add-dependency |
| invoke returns -1 | TFLM Invoke() failed | Check model schema version |
| heap OOM | Arena + model exceeds free heap | Reduce arena or use smaller model |
| unsupported op | Conv2D not in op resolver | Add op to MicroMutableOpResolver |

## Risks

1. esp-tflite-micro fetch may fail on Windows (network/git issues)
2. Arena may need tuning per model
3. Binary size may exceed ESP32-S3 flash (4MB max, we use ~1.5MB)

## Success Criteria

- Stub build passes ✅
- TFLM build passes ✅
- Flash succeeds on ESP32-S3 ✅
- MODEL_PROFILER logs appear on UART ✅
- invoke_us > 0 and sensible range ✅
- No heap OOM ✅
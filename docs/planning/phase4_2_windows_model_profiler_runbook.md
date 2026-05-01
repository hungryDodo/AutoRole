# Phase 4.2: Windows Model Profiler Runbook

## Objective
Add esp-tflite-micro dependency to the stub profiler and verify the TFLM build compiles.

## Background
Phase 4.1 created the `swarmsense_model_profiler` component skeleton:
- Stub init/invoke with synthetic results
- `CONFIG_AUTOROE_MODEL_PROFILER_ENABLE`, `CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM`, `CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES` in Kconfig
- Minimal FlatBuffer stub with valid magic bytes

Phase 4.2 must wire in real TFLM inference.

## Step 1: Add esp-tflite-micro to manifest

File: `firmware/esp32s3_swarmsense/main/dependencies.esp32s3.example.csv`

Add:
```
esp-tflite-micro,esp-tflite-micro,https://github.com/espressif/esp-tflite-micro#main
```

Check if IDF component registry has it: https://components.espressif.com/component/esp-tflite-micro

## Step 2: Enable TFLM in sdkconfig

Add to `sdkconfig.defaults`:
```
CONFIG_AUTOROE_MODEL_PROFILER_ENABLE=y
CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y
CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES=4096
```

Or use `idf.py menuconfig` after setting defaults.

## Step 3: Update CMakeLists.txt for TFLM build

File: `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt`

Add `REQUIRES esp-tflite-micro`:
```
idf_component_register(
    SRCS "swarmsense_model_profiler.c" "model_data/model_data.cc"
    INCLUDE_DIRS "include" "model_data"
    REQUIRES esp-tflite-micro
)
```

## Step 4: Replace stub with TFLM inference

File: `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/swarmsense_model_profiler.c`

Replace the `#ifdef CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM` TODO section with:

```c
// Initialize TFLM
static TfLiteModel* s_model = NULL;
static TfLiteInterpreter* s_interpreter = NULL;

int swarmsense_model_profiler_init(void) {
    s_model = TfLiteModelCreateFromFile("/flash/model_ro/dscnn_v2.fb");
    if (!s_model) return -1;

    TfLiteInterpreterOptions* opts = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetArenaAllocationFromBytes(opts, CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES);

    s_interpreter = TfLiteInterpreterCreate(s_model, opts);
    if (!s_interpreter) return -1;

    TfLiteInterpreterAllocateTensors(s_interpreter);
    return 0;
}

int swarmsense_model_profiler_invoke(...) {
    // Set input tensor, invoke, read output
}
```

## Step 5: Replace model data with real compiled FlatBuffer

Replace `model_data/model_data.cc` with the actual exported model.

## Build Commands (Windows)

```bash
cd firmware/esp32s3_swarmsense
idf.py set-target esp32s3
idf.py reconfigure
idf.py build
```

Expected output: Clean build with TFLM linked in.

## Troubleshooting

### esp-tflite-micro not found
- Check component manifest path
- Run `idf.py install-python-packages esp-tflite-micro`
- Or manually clone to `components/esp-tflite-micro`

### FlatBuffer parse error
- Verify model magic bytes: `0x4C, 0x41, 0x54, 0x46`
- Validate with `flatc --strict-json -o /dev/null model.fbs`

### Arena too small
- DS-CNN v2 needs ~4-8 KB
- Set `CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES=8192`

## Success Criteria
- [ ] `idf.py build` completes without errors
- [ ] Profiler init/invoke functions linked to TFLM
- [ ] Inference time logged via `MODEL_PROFILER_RESULT`
- [ ] `MODEL_PROFILER_INIT` shows TFLM mode in logs
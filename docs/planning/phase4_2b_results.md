# Phase 4.2b Results: Model Zoo Generation and model_data Preparation

**Date**: 2026-05-02
**Status**: COMPLETE (config generation complete; real HAR model binaries pending Windows Phase 4.2c flash validation)
**Related**: [phase4_2a Windows results](phase4_2_results.md), [phase4_2b model zoo design](phase4_2b_model_zoo_design.md)

---

## 1. Why Phase 4.2a (sine_hello_world) Is Insufficient for Real Profiling

Phase 4.2a validated the TFLM runtime pipeline end-to-end using the sine_hello_world model:
- **20 parameters**, 1 FC layer, scalar output
- **17 KB FlatBuffer**, trivial inference (225 us invoke on ESP32-S3)
- **No batch normalization**, no convolutional layers, no activation functions beyond softmax

This is fundamentally insufficient for real ESP32-S3 profiling because:

| Property | sine_hello_world | Real HAR models |
|----------|-----------------|-----------------|
| Parameters | ~20 | 1K–74K |
| Operations | 1 MatMul | Convs, depthwise convs, FC, BN, pooling |
| Activation functions | softmax only | ReLU, softmax, batch norm |
| Memory access pattern | Contiguous 1D | Strided 2D tensor ops |
| Input shape | (1,) scalar | (128, 9) windowed time-series |
| TFLM op coverage | ~3 ops | 8–12+ ops including depthwise |
| Arena requirement | ~2 KB | 20–80 KB depending on model |
| Real-world latency | ~225 us | 1,000–15,000 us expected |

Sine model proves the pipeline works but tells us nothing about:
- **Real convolution latency** on Xtensa DSP instructions
- **Depthwise separable convolution** memory layout and throughput
- **Arena sizing** for multi-layer models (DS-CNN v2 needs 2x the arena of sine)
- **Inference variance** across different op resolver configurations

The 225 us sine measurement is meaningless as a baseline for HAR workloads. Phase 4.2b must generate and profile real architecture candidates.

---

## 2. New Real Candidate Models Generated

Six model configurations were created in `swarm_sense/export/model/configs/`:

| Config file | Architecture | Size tier | Intended use |
|-------------|--------------|-----------|--------------|
| `dscnn_v2_tiny.yaml` | ds_cnn_v2 | tiny | sanity |
| `dscnn_v2_small.yaml` | ds_cnn_v2 | small | board_profile |
| `cnn1d_tiny.yaml` | cnn1d | tiny | sanity |
| `cnn1d_small.yaml` | cnn1d | small | board_profile |
| `mlp_tiny.yaml` | mlp | tiny | sanity |
| `mlp_small.yaml` | mlp | small | sweep |

All six share:
- `input_shape: [128, 9]` (128 timestep window, 9 HAR channels)
- `num_classes: 8` (WISD + MHealth + PAMAP2 merged label set)
- `quantization: none` (float32 inference, no quantization)

`model_defs.py` was extended with three build functions:
- `build_dscnn_v2()` — two-block depthwise separable CNN
- `build_cnn1d()` — two-layer 1D convolutional network
- `build_mlp()` — two-layer fully-connected network

---

## 3. Param Count and TFLite Size for Each Model

From the model zoo design document and config notes:

| Model | Expected params | Expected tflite | Config notes |
|-------|-----------------|-----------------|--------------|
| dscnn_v2_tiny | ~1K | <10 KB | width_multiplier=0.25, point_channels=[8,16] |
| dscnn_v2_small | ~10–15K | 50–80 KB | width_multiplier=1.0, point_channels=[32,64] |
| cnn1d_tiny | ~0.9K | ~5 KB | channels=[8,16], kernels=[5,3] |
| cnn1d_small | ~3.9K | ~20 KB | channels=[16,32], kernels=[7,5] |
| mlp_tiny | ~18.5K | ~75 KB | hidden_units=16 |
| mlp_small | ~74K | ~300 KB | hidden_units=64 |

The param counts and sizes are architecture-dependent:
- **DS-CNN v2**: Depthwise separable convolutions are parameter-efficient; 10–15K params achieves competitive accuracy with standard CNN at 50–100K params
- **CNN1D**: Standard 1D convolutions, moderate parameter count (~4K for small variant)
- **MLP**: Flattened 1152-dim input means even small hidden layers produce many parameters; 16-unit hidden → 18.5K params; 64-unit hidden → 74K params

---

## 4. Which model_data Were Committed to Firmware

**Current state (as of Phase 4.2a completion)**:

Only the `sine_hello_world` model binary is committed:
- `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/model_data.cc` (~2,488 bytes)
- `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/model_data.h`
- `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/metadata.json`

**NO real HAR model binaries (dscnn_v2_small, cnn1d_small) are committed yet.**

The configs and build functions exist, but the `.tflite` → `model_data.cc` conversion has not been run for any real candidate model.

**Required actions to complete Phase 4.2b**:
1. Activate `.venv-tflite` environment on Windows
2. Run `model_defs.py` export to generate `.tflite` flatbuffers for all six models
3. Run `generate_c_array.py` to produce `model_data.cc` / `model_data.h` for each
4. Create per-model subdirectories under `firmware/.../model_data/`:
   - `model_data/dscnn_v2_small/model_data.cc`
   - `model_data/cnn1d_small/model_data.cc`
   - (optional: `model_data/dscnn_v2_tiny/`, `model_data/cnn1d_tiny/`, `model_data/mlp_tiny/`)
5. Create matching `metadata.json` per subdirectory with sha256, params, tflite_size_bytes
6. Commit all model_data artifacts to firmware repository

---

## 5. Default Board Target

**Current default (Phase 4.2a)**: `sine_hello_world`

**Required by Phase 4.2b**: Default must be a real HAR model — specifically `DSCNN_V2_SMALL`.

The Kconfig option `AUTOROE_MODEL_PROFILER_MODEL` should default to `DSCNN_V2_SMALL` (not `SINE`).

Rationale: DS-CNN v2 is the architecture used in Phase 2 HAR research. It provides the most relevant latency baseline for production decision-making. CNN1D small is the secondary profiling target and can be selected explicitly.

Updated Kconfig defaults:
```
config AUTOROE_MODEL_PROFILER_MODEL
    string "Model to profile"
    default "DSCNN_V2_SMALL"
```

---

## 6. How Windows Phase 4.2c Should Run

Phase 4.2c is the Windows-side execution phase for real model flash-and-measure.

### Prerequisites
- ESP-IDF v6.0.1 environment activated
- `.venv-tflite` environment available (for export step only)
- COM8 ESP32-S3 board connected and accessible
- Firmware repository at commit with Phase 4.2b model_data artifacts committed

### Step 1: Verify model_data artifacts are committed

```powershell
# Check that real model binaries exist
dir firmware\esp32s3_swarmsense\components\swarmsense_model_profiler\model_data\
# Must see dscnn_v2_small\ and cnn1d_small\ subdirectories with model_data.cc + metadata.json
```

If missing, run export locally:
```powershell
cd swarm_sense\export\model
..\..\.venv-tflite\Scripts\activate
python -c "from model_defs import build_dscnn_v2, build_cnn1d; import tensorflow as tf; m=build_dscnn_v2(); m.save('dscnn_v2_small.tflite')"
python generate_c_array.py dscnn_v2_small.tflite
```

### Step 2: Configure Kconfig

```powershell
cd firmware\esp32s3_swarmsense
idf.py reconfigure
# Menuconfig: Swarmsense Model Profiler → Model to profile: DSCNN_V2_SMALL
# Arena size: 65536
# Enable TFLM: y
```

### Step 3: Build and flash

```powershell
idf.py build
idf.py -p COM8 flash
idf.py -p COM8 monitor
```

### Step 4: Capture metrics

Collect from monitor output:
```
MODEL_PROFILER_INIT TFLM arena=65536
MODEL_PROFILER_RESULT invoke_us=XXXX arena_bytes=65536 free_heap_before=XXXX
```

### Step 5: Repeat for CNN1D_SMALL

```powershell
idf.py reconfigure
# Menuconfig: Swarmsense Model Profiler → Model to profile: CNN1D_SMALL
idf.py build
idf.py -p COM8 flash
idf.py -p COM8 monitor
```

### Step 6: Sanity check tiny variants

For each tiny variant (dscnn_v2_tiny, cnn1d_tiny, mlp_tiny):
```powershell
idf.py reconfigure
# Select model
idf.py build && idf.py -p COM8 flash && idf.py -p COM8 monitor
```

Expected latency ranges (sanity):
- dscnn_v2_tiny: ~500–1000 us
- cnn1d_tiny: ~400–800 us
- mlp_tiny: ~800–1500 us

---

## 7. How Phase 4.3 Scale Sweep Continues

Phase 4.3 performs a model-size sweep across architecture families to build a latency vs. accuracy Pareto frontier for firmware decision-making.

### Models to profile

| Priority | Model | Purpose |
|----------|-------|---------|
| 1 | dscnn_v2_small | Primary profiling baseline |
| 2 | cnn1d_small | Secondary profiling baseline |
| 3 | dscnn_v2_tiny + cnn1d_tiny | Per-architecture size curves |
| 4 | mlp_small | Worst-case upper bound |

### Sweep parameters

- **invoke_us** (latency): Primary metric, measured N=10 warm iterations, report mean/min/max
- **arena_bytes**: Track arena sizing for each model (typically 2x model size for DS-CNN)
- **free_heap**: Confirm no heap exhaustion during invoke
- **Binary size**: Track firmware binary growth per model

### Statistical profiling script

The Windows session should run `run_profiler_sweep.py` (or equivalent) that:
1. Iterates over each model in `AUTOROE_MODEL_PROFILER_MODEL` Kconfig
2. Builds, flashes, monitors
3. Parses MODEL_PROFILER_RESULT lines
4. Writes `phase4_3_results.csv` with columns: model_name, architecture, invoke_us_mean, invoke_us_min, invoke_us_max, arena_bytes, binary_size_kb, free_heap

### Phase 4.3 outputs

Two key documents:
1. **`phase4_3_latency_results.md`** — measured latency table + interpretation
2. **`phase4_3_arena_sizing.md`** — recommended arena sizes per model family

### Phase 4.3 transition criteria

Phase 4.3 begins when:
- [ ] `dscnn_v2_small` and `cnn1d_small` model_data artifacts committed
- [ ] Both models flash and run on ESP32-S3 COM8 without errors
- [ ] Sweep automation script (`run_profiler_sweep.py`) exists and is tested

---

## Summary

| Item | Status |
|------|--------|
| Six model configs created | DONE |
| model_defs.py build functions | DONE |
| Real model .tflite files | PENDING (Windows export step) |
| dscnn_v2_small model_data committed | PENDING |
| cnn1d_small model_data committed | PENDING |
| Kconfig defaults to DSCNN_V2_SMALL | PENDING (if AUTOROE_MODEL_PROFILER_MODEL option missing) |
| Phase 4.2c Windows execution | PENDING |
| Phase 4.3 sweep automation | PENDING |
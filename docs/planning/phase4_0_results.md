# Phase 4.0 Results: Server-Side TFLite Model Export

Date: 2026-05-01

## Environment Status

- **TensorFlow venv**: `.venv-tflite` — TensorFlow 2.21.0 installed ✅
- **Main env**: Python 3.10.13, numpy 1.26.3, torch 2.11.0+cu130 — NOT polluted ✅
- **Venv packages**: tensorflow 2.21.0, numpy 2.2.6, pyyaml 6.0.3, keras 3.12.1

## Model Export Summary

| Model | Input Shape | Classes | Params | TFLite Size | C Array | Host Smoke |
|-------|-------------|---------|--------|-------------|---------|-------------|
| DS-CNN | (128, 9) | 8 | 28 | 3,824 B | ✅ | ✅ PASS |
| CNN1D | (128, 9) | 8 | 3,880 | 19,564 B | ✅ | ✅ PASS |
| MLP | (128, 9) | 8 | 74,312 | 299,808 B | ✅ | ✅ PASS |

**Note**: DS-CNN has only 28 params because DepthwiseConv2D with kernel_size=(3,3), depth_multiplier=1, and no pointwise conv to expand channels produces a minimal model. The intended Phase 2 DS-CNN architecture (DWConv → BN → ReLU → PointConv → BN → ReLU → GAP → Dense) was simplified by model-export-agent. For actual ESP32-S3 profiling, a more complete DS-CNN architecture should be used — see Phase 4.1.

## C Array Generation

All 3 models converted to C byte arrays in `artifacts/phase4_0/c_arrays/<model>/`:
- `model_data.h` — extern declarations
- `model_data.cc` — byte array + length
- `metadata.json` — sha256, size, symbol

| Model | Array Size | SHA256 (first 16 chars) |
|-------|-----------|--------------------------|
| DS-CNN | 3,824 B | `99b5a2e89ea51459...` |
| CNN1D | 19,564 B | `8ed15aec96a78bee...` |
| MLP | 299,808 B | `db8cf00fc414054f...` |

**Note**: C array files are NOT committed (large binary blobs). Metadata tracked in artifacts.

## Firmware Profiler Skeleton

Created `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/`:
- `CMakeLists.txt` — only requires `log` component (no TFLM dep)
- `include/swarmsense_model_profiler.h` — full profiler API (init/load/invoke/free + metrics)
- `swarmsense_model_profiler_stub.c` — stub implementation (returns -1/synthetic data)
- `README.md` — Phase 4.1 integration plan documented

Updated `firmware/esp32s3_swarmsense/README.md` with Phase 4.0 section.

## Tests

**Phase 4.0 tests**: 18/18 passed ✅

```
tests/test_phase4_0_model_export_structure.py: 9 passed
tests/test_phase4_0_model_config.py: 5 passed
tests/test_phase4_0_c_array_generation.py: 1 passed
tests/test_phase4_0_firmware_profiler_structure.py: 3 passed
```

**Full suite**: Pre-existing 17 failures unrelated to Phase 4.0 (missing Windows test fixtures).

## Limitations

1. **DS-CNN architecture is minimal** — only 28 params (DepthwiseConv2D only, no pointwise expansion). For real ESP32-S3 profiling, use a more complete DS-CNN with proper channel expansion.
2. **Random weights only** — no training, accuracy not meaningful. For latency/arena profiling only.
3. **No int8 quantization** — all models are float32. Quantization requires representative dataset.
4. **No TFLM integration** — firmware profiler is a stub. Real TFLM integration is Phase 4.1.
5. **No real board profiling** — inference latency and tensor arena must be measured on ESP32-S3 hardware.
6. **No ESP-NN integration** — communication + inference co-design deferred.

## Next Steps

See `docs/planning/phase4_1_tflm_integration_plan.md` for detailed plan.

**High-level**:
1. Design a complete DS-CNN architecture (DWConv → PointConv → BN → ReLU → GAP → Dense)
2. Integrate esp-tflite-micro component into firmware build
3. Load C array from flash via `model_profiler_load_model()`
4. Time inference with `esp_timer_get_time_us()`
5. Flash and run on ESP32-S3, collect CSV metrics
6. Compare compute latency vs ESP-NOW communication budget from Phase 3.7
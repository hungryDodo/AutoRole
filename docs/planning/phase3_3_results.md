# Phase 3.3 Results — DS-CNN Model Export + Host Inference Smoke

**Date:** 2026-04-28
**Status:** COMPLETE

## Model Export Contract

- Document: `docs/planning/phase3_3_model_export_contract.md` — DEFINED
- TFLite conversion: SKIPPED (TensorFlow not available)
- PyTorch torchscript: AVAILABLE
- C array generation: AVAILABLE

## DS-CNN Export Script

- `swarm_sense/export/model/export_dscnn_torchscript.py` — creates .pt + metadata JSON
- `swarm_sense/export/model/generate_c_array.py` — converts .pt → C header

## Host Inference Smoke

- `swarm_sense/export/model/host_smoke/run_dscnn_host_smoke.py` — PASSED
- Pipeline verified: window → DSCNN → [label, confidence, margin] → protocol message
- All validation checks passed

## Model Metadata

| Parameter | Value |
|-----------|-------|
| Architecture | DSCNNBaseline |
| hidden_channels | 32 |
| Parameters | ~50K |
| Estimated flash | ~200 KB |
| Input shape | (1, 512, 9) |
| Output shape | (1, 13) |

## swarmsense_model Stub Component

- `firmware/esp32s3_swarmsense/components/swarmsense_model/` — CREATED
- Provides deterministic synthetic inference
- Allows app_main.c to test full pipeline without TFLM

## TFLM Integration Plan

- `docs/planning/phase3_3_tflm_espnn_integration_plan.md` — CREATED
- Clear separation: stub vs real TFLM integration
- Phase 3.4 recommended direction: ESP-IDF build with model stub

## Tests

| Test File | Count | Result |
|-----------|-------|--------|
| test_dscnn_host_inference_smoke.py | 4+ | PASS |
| test_model_export_contract.py | 5 | PASS |

## What Was Skipped

- TFLite conversion — requires TensorFlow
- int8 quantization — requires TF + representative dataset
- Real ESP-NN integration — deferred to Phase 3.4+

## Phase 3.4 Recommended Direction

1. **Option A**: ESP-IDF build with swarmsense_model stub — verify component wiring
2. **Option B**: Real TFLM integration — add esp-tflite-micro component
3. **Option C**: ESP-NOW two-node smoke — real hardware metadata exchange
4. **Option D**: Real board profiling — measure inference latency/heap
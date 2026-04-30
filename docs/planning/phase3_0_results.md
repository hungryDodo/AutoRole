# Phase 3.0 Results — Router Export Readiness

**Date:** 2026-04-28
**Status:** IN PROGRESS

## Selected Hardware Candidate Router

**margin_router_v2_t0.3** — margin-based specialist selection router

## Why margin_router_v2_t0.3 (not calibrated_confidence or learned)

1. **Cross-dataset stability**: F1=0.770±0.014 on MHEALTH (3-seed), F1=0.851±0.032 on PAMAP2
2. **Robustness**: calibrated_confidence fails on MHEALTH (-0.2 pp vs no_comm)
3. **Simplicity**: Only requires margin computation (top1 - top2), no temperature tuning
4. **learned routers collapsed**: learned_linear_router → node 0 always; learned_rule_grid → worst router

## Router Message Size

| Message Field | Type | Bytes |
|---|---|---|
| node_id | uint8 | 1 |
| predicted_label | uint8 | 1 |
| confidence_q | int16 | 2 |
| margin_q | int16 | 2 |
| seq_id | uint16 | 2 |
| timestamp_ms | uint32 | 4 |
| **Total** | | **12 bytes** |

## Communication Savings vs full_logits

| Scheme | Bytes/3nodes | Savings vs full_logits |
|--------|-------------|----------------------|
| no_comm | 0 | 100% |
| label_only | 3 | 98.1% |
| margin_router_metadata | 36 | 76.9% |
| topk_logits_k1 | 6 | 96.2% |
| topk_logits_k2 | 12 | 92.3% |
| full_logits | 156 | 0% |

**Target: margin_router_metadata at 36 bytes/3nodes = 76.9% savings**

## ESP32-S3 Dual-Core Runtime Mapping

**Note:** Final task affinity (which core runs which task) requires empirical profiling with `esp_ipc_call_holding()` and `esp_ipc_release()` or FreeRTOS `vTaskCoreAffinitySet()`. The assignment here is a starting point based on cache behavior; verify with esp_timer benchmarks.

| Core | Role | Tasks |
|------|------|-------|
| CPU0 (PRO_CPU) | TinyML inference | sensor_task, inference_task, result_queue |
| CPU1 (APP_CPU) | Communication/routing | comm_rx_task, router_task, comm_tx_task, monitor_task |

**Key insight**: Router computation is <1ms — dominated by communication latency (~2ms per round)

## Host-Side Verifiable Items

✅ margin_router_v2 logic verified (28+ tests in test_specialist_routing.py)
✅ Threshold quantization verified (307 with scale=1024)
✅ Message size = 12 bytes verified
✅ No dataset dependency (works with any num_classes)
✅ Router config JSON schema validated

## Must Wait for Real Hardware

- TFLM/ESP-NN inference latency (50-200ms estimate, need board measurement)
- ESP-NOW TX/RX latency per message (1-3ms estimate)
- Heap/arena usage during inference (40-60KB estimate)
- Dual-core scheduling overhead
- Real end-to-end latency (window collection 10s + inference + comm)

## Phase 3.1 Recommended Next Steps

1. **Host C router smoke test**: Compile margin_router.c with gcc, run basic tests
2. **ESP-IDF integration prep**: Verify ESP-IDF project structure, prepare TFLM model conversion
3. **TFLM/ESP-NN model export**: Convert DSCNN to TFLM flatbuffer for ESP32-S3
4. **Real board profiling**: Measure actual inference latency, heap usage, comm latency

## Files Created

- `swarm_sense/export/router/` (directory)
- `swarm_sense/export/router/export_margin_router.py`
- `swarm_sense/export/router/margin_router.h`
- `swarm_sense/export/router/margin_router.c`
- `swarm_sense/export/router/router_config.json`
- `swarm_sense/export/router/README.md`
- `swarm_sense/export/router/message_budget.csv`
- `swarm_sense/export/router/configs/margin_router_v2_t0_3.yaml`
- `docs/planning/phase3_0_router_deployment_spec.md`
- `docs/planning/phase3_0_message_budget.md`
- `docs/planning/phase3_0_esp32s3_runtime_projection.md`
- `tests/test_router_export.py`
- `tests/test_message_budget.py`

## Verification Checklist

- [ ] router deployment spec exists
- [ ] fixed-point router export files exist
- [ ] message budget doc/csv exists
- [ ] ESP32-S3 runtime projection doc exists
- [ ] router export tests pass
- [ ] compileall passes
- [ ] pytest passes (0 failed)
- [ ] no datasets/ writes
- [ ] no hardcoded absolute paths
- [ ] no firmware主线 changes
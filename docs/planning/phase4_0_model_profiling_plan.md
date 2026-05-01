# Phase 4.0: Model Profiling on ESP32-S3 Hardware

Last updated: 2026-05-01

## Goal

Measure real ESP32-S3 inference latency, tensor arena memory, and heap usage
for TFLite Micro models with random weights. This bridges the gap between
server-side model export (Phase 3.3) and full hardware deployment.

## Motivation

Phase 3.7 established the ESP-NOW communication baseline (~1 packet/s,
1017ms inter-arrival). Phase 4.0 measures the **compute** side of the
compute-vs-communication tradeoff. Without hardware latency numbers, we
cannot answer the critical question: given a 1-second communication
budget, how much inference work can each node perform?

## Plan

### Step 1: Generate Random-Weight TFLite Models (Server-side)

Create a Python script that generates TFLite models with random weights
for each architecture. No training data is needed -- only model topology
matters for latency benchmarking.

| Model | Architecture | Approx. Params | Notes |
|-------|-------------|----------------|-------|
| DS-CNN | Depthwise separable convolutional | ~10K | Primary candidate from Phase 2.4 |
| MLP | 2-layer fully connected | ~148K | Baseline, largest model |
| CNN1D | 1D convolutional | ~12K | Lightweight alternative |

### Step 2: Export as C Arrays for ESP-IDF

- Convert each `.tflite` model to a C byte array using `xxd -i` or a
  Python export script (extending the Phase 3.3 export pipeline)
- Include the generated arrays in an ESP-IDF component
- Verify model data integrity (checksum or round-trip load)

### Step 3: Flash Model Profiling Firmware

- Create a dedicated profiling app that:
  1. Loads each TFLite model into a TFLM interpreter
  2. Runs N iterations (e.g., 100) of inference with random input
  3. Records: invoke latency (us via `esp_timer_get_time`), tensor arena
     size (bytes), and heap watermark (`heap_caps_get_free_size`)
- Output CSV metrics via serial for post-processing with existing parser
- Test all three architectures (DS-CNN, MLP, CNN1D)

### Step 4: Compare Latency vs Profiled ESP-NOW Performance

- Phase 3.7 ESP-NOW baseline: ~1 packet/s, ~1017ms inter-arrival
- Phase 4.0 inference latency: [TBD]
- Key analysis: is compute or communication the bottleneck?
  - If inference << communication: node has idle compute capacity
  - If inference ~ communication: balanced, may need scheduling
  - If inference >> communication: compute-bound, need lighter model

### Step 5: No Training Data Required

Random weights are sufficient for latency benchmarking because:
- Inference latency depends only on model architecture (ops, tensor sizes),
  not on weight values
- Memory usage (arena size, heap) is architecture-determined
- Only functional correctness requires trained weights

## Dependencies

- ESP-IDF v6.0.1 with TFLM component (from Phase 3.3-3.4)
- esp_timer for microsecond-accurate timing
- heap_caps for memory tracking
- Python 3.10+ with `tensorflow` for model generation

## Success Criteria

1. Each model loads and runs inference on ESP32-S3 without crash
2. Latency, arena, and heap metrics are logged to serial
3. Results are parsed into a comparison table
4. Clear answer to "compute or communication bottleneck?"

## Prior Art

- Phase 3.3: TFLM/ESP-NN DS-CNN model export + host inference smoke
- Phase 3.4: ESP-IDF build + QEMU smoke verification
- Phase 3.7: Two-node ESP-NOW profiling with CSV metrics

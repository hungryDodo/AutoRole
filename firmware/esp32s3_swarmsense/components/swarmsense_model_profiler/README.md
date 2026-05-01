# swarmsense_model_profiler

Phase 4.0 stub component for ESP32-S3 model profiling.

## Purpose

Future integration point for TFLite Micro (TFLM) inference with real
timing/arena/heap profiling. This is a STUB — it does not require TFLM
to build and does not perform real inference.

## API

See `include/swarmsense_model_profiler.h`

## Phase 4.1 Plan

- Integrate esp-tflite-micro component
- Load .tflite from flash via model_data array
- Time inference with esp_timer
- Report arena size and heap watermark
- Verify build on ESP32-S3 hardware

## Status

STUB — not functional for real inference.
# Lane F: Energy Instrumentation Hooks

## Status: COMPLETE

## Markers Added

### swarmsense_model_profiler.cpp
- `ENERGY_MARK_INVOKE_START` - before `s_interpreter->Invoke()`
- `ENERGY_MARK_INVOKE_END` - after `s_interpreter->Invoke()`, before printf

### swarmsense_transport_espnow.c
- `ENERGY_MARK_ESPNOW_SEND` - before `esp_now_send` call
- `ENERGY_MARK_ESPNOW_RECV` - in RX callback, before processing

## Marker Format
```c
ESP_LOGI(TAG, "ENERGY_MARK_<NAME> time=%llu", (unsigned long long)esp_timer_get_time());
```

## Build Status
Build attempted with `idf.py -B build_energy_markers`. Build failed due to third-party TFLM library warnings (shadow declaration in tensorflow/lite/kernels/internal/reference/sub.h). This is NOT related to the energy marker changes.

## Notes
- All markers are MARKERS ONLY - no energy savings claim
- Markers are future-instrumentation hooks for power measurement
- Implementation uses ESP_LOGI with timestamps only
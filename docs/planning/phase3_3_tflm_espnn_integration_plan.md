# Phase 3.3: TFLM/ESP-NN Integration Plan

**Date:** 2026-04-28
**Status:** STUB COMPLETE — Real TFLM deferred to Phase 3.4+

## Current Status

| Component | Status |
|-----------|--------|
| swarmsense_model (stub) | DONE — synthetic inference |
| swarmsense_router | DONE (Phase 3.2) |
| swarmsense_protocol | DONE (Phase 3.2) |

## ESP-IDF File Layout for Model Integration

```
firmware/esp32s3_swarmsense/
  components/
    swarmsense_model/
      CMakeLists.txt
      include/swarmsense_model.h      ← inference API
      swarmsense_model_stub.c         ← stub (current)
      swarmsense_model_tflm.c         ← TFLM impl (Phase 3.4+)
      model_data.cc                   ← model weights as C array (Phase 3.4+)
```

## Expected app_main Flow (Future)

```c
// Phase 3.4+ — when real model is integrated
void app_main(void) {
    // 1. Initialize model
    swarmsense_model_init();  // loads model_data[], allocates tensor arena

    // 2. For each window:
    inference_result_t result;
    swarmsense_model_infer(window_buffer, WINDOW_SIZE, IN_CHANNELS, &result);

    // 3. Encode router message
    router_msg_t msg = {
        .node_id = THIS_NODE_ID,
        .predicted_label = result.predicted_label,
        .confidence_q = result.confidence_q,
        .margin_q = result.margin_q,
        .seq_id = window_counter++,
        .timestamp_ms = esp_timer_get_time_ms()
    };

    // 4. Send via protocol
    uint8_t buf[16];
    swarmsense_encode_msg(&msg, buf, sizeof(buf));
    esp_now_send(broadcast_addr, buf, 12);
}
```

## What Can Be Tested on Host/QEMU

- Model structure and parameter counting
- Stub inference returns valid ranges
- Router selection with stub outputs
- Protocol encode/decode roundtrip

## What Requires Real ESP32-S3

| Item | Priority |
|------|----------|
| TFLM tensor arena allocation | MUST MEASURE |
| ESP-NN kernels for DS-CNN | MUST VERIFY |
| Real inference latency | MUST MEASURE |
| Heap usage during inference | MUST MEASURE |
| Flash model loading | MUST VERIFY |

## Risks and Mitigations

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| TFLite ops unsupported on ESP32-S3 | Medium | Use ESP-NN instead of generic TFLM |
| Tensor arena too large | Medium | Use tiny model (hidden_channels=32) first |
| Quantization mismatch | High | Use float32 initially, int8 later |
| Channel/layout mismatch PAMAP2/MHEALTH | Low | Use per-dataset model or flexible input |

## Phase 3.4 Options

1. **ESP-IDF build with model stub** — verify component wiring
2. **Real TFLM integration** — add esp-tflite-micro component
3. **ESP-NOW two-node smoke** — real hardware metadata exchange
4. **Real board profiling** — measure inference latency/heap
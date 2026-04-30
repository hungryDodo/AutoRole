# ESP-IDF Router Component for ESP32-S3

Isolated ESP-IDF integration path for Phase 3.2 router + protocol smoke.
NOT connected to mainline esp32_firmware/ or swarm_firmware/.

## Components

### swarmsense_model (NEW — stub)
- Provides `swarmsense_model_infer()` — returns synthetic logits/label/margin
- Stub allows app_main.c to test inference → router → protocol pipeline without TFLM
- Real TFLM integration deferred to Phase 3.4+

### swarmsense_router
- margin_router_v2 fixed-point specialist selection
- API: `swarmsense_select_specialist()`

### swarmsense_protocol
- Metadata message encode/decode for ESP-NOW

## Build
```bash
cd firmware/esp32s3_swarmsense
idf.py set-target esp32s3
idf.py build
```
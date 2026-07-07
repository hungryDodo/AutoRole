# Phase 4.21D Windows Main Final Smoke

## Status: **PASS**

| Metric | Value |
|--------|-------|
| Source | origin/main @ ec4353c |
| Default model | nas_cnn1d_32_2_5_int8 |
| Model override | NONE (default) |
| invoke_us | 23797 |
| arena | 65536 |
| heap | 234752 |
| INIT_OK | True |
| MODEL_PROFILER_RESULT | Present |

## Verdict

**origin/main builds, flashes, and invokes correctly on ESP32-S3 with nas_cnn1d_32_2_5_int8 as the production default.**
No model override required. invoke_us=23797 matches the 44-sample paper-quality distribution (mean=23797.7us, std=1.3us).

Phase 4.21 production default deployment is complete and verified on real hardware.

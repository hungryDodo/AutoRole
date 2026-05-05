# Phase 4.21B Windows Default Candidate Smoke

## Status: PASS

| Metric | Value |
|--------|-------|
| Expected model | nas_cnn1d_32_2_5_int8 |
| Default selected | YES (no override flag) |
| invoke_us | 23797 |
| arena | 65536 |
| heap | 234752 |
| INIT_OK | True |
| MODEL_PROFILER_RESULT | Present |

## Evidence

- Build: PASS (no -DAUTOROE_MODEL_PROFILER_MODEL flag)
- Flash: PASS (COM8)
- Monitor: PASS (invoke_us=23797)
- Matches 44-sample distribution (mean=23797.7us, std=1.3us)

## Verdict

The production default candidate branch builds, flashes, and invokes correctly on ESP32-S3 with nas_cnn1d_32_2_5_int8 as the default model. No manual model override required.

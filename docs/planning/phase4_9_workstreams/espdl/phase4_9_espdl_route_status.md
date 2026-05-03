# Phase 4.9 ESP-DL Route Status

## Route Classification

**ESP-DL is a parallel feasibility route**, not the production route.

| Route | Status | Purpose |
|-------|--------|---------|
| TFLM + ESP-NN | **Production route** | Mainstream ESP32-S3 deployment |
| ESP-DL | **Parallel feasibility route** | Exploring alternative ESP-DL export path |

## Current Capabilities (Phase 4.9 Layer 0)

This layer establishes the foundation for ESP-DL export pipeline:

### Probe (`espdl_probe.py`)
- Detects availability of: `espdl`, `esp_ppq`, `ppq`, `esp-idf`
- Outputs structured JSON with version and status
- **Validates environment readiness** without installing heavy dependencies

### Config Schema (`espdl_config_schema.py`)
- Supports YAML validation for ESP-DL configurations
- Defines model, quantization, memory, and espdl-specific sections
- `validate_config()` function returns (is_valid, error_message)

### Templates
- `cnn1d_small_espdl_config.yaml`: Reference config for CNN1D Small INT8
- `nas_candidate_espdl_template.yaml`: Search space for NAS exploration

## What CAN Be Done Now

1. **Probe validation**: Confirm ESP-DL environment availability
2. **Config validation**: Validate YAML configs against schema
3. **Template exploration**: Use templates to understand parameter space

## What Requires Subsequent Spike

The following require a dedicated ESP-DL spike (Layer 1+):

1. **Real .espdl file conversion**: Converting Keras/TensorFlow models to .espdl format
2. **Board profiling**: Actual performance benchmarking on ESP32-S3 hardware
3. **PPQ integration**: Full pipeline integration with esp_ppq for quantization

## Next ESP-DL Spike Target

**CNN1D_SMALL_INT8**

This is the recommended target for the next ESP-DL spike because:
- Established model architecture (not NAS-generated)
- Well-understood quantization requirements
- Clear memory budget constraints (512KB SRAM)
- Matches existing TFLM export pipeline target

## Blocker Summary

| Blocker | Severity | Notes |
|---------|----------|-------|
| espdl package not installed | High | Run `pip install esp-dl` |
| esp_ppq not installed | Medium | Run `pip install esp-ppq` |
| esp-idf not in PATH | Medium | Requires IDF installation |
| No hardware for profiling | Low | Board testing deferred to hardware phase |

## Timeline Notes

- **Phase 4.9 Layer 0**: Probe + Schema + Config (COMPLETE)
- **Phase 4.9 Layer 1**: Real ESP-DL conversion spike (SUBSEQUENT)
- **Phase 4.9 Layer 2**: Hardware profiling on ESP32-S3 (FUTURE)

# ESP-DL Parallel Feasibility Route — Phase 4.4-v3c Status

## Route Classification

| Route | Status | Phase 4.5 Blocking? |
|-------|--------|---------------------|
| TFLM+ESP-NN (mainline) | PRIMARY | Yes |
| ESP-DL (parallel) | FEASIBILITY | No |

## Decision: YES — Parallel Feasibility Route

ESP-DL is designated as a **parallel feasibility route**, not a blocking path.

## What This Means

1. **Not blocking**: Phase 4.5 Windows work proceeds independently on TFLM+ESP-NN
2. **Future comparison**: Enable ESP-DL vs TFLM+ESP-NN benchmark on same ESP32-S3 hardware
3. **Spike route**: Maintain capability for potential future use if TFLM+ESP-NN hits constraints
4. **Requires preprocessing**: BatchNorm folding needed for DS-CNN export

## Current Status

### Completed
- [x] Route designation changed from "NO" to "parallel feasibility route"
- [x] Created ESP-DL directory structure under `swarm_sense/export/espdl/`
- [x] ESP-DL probe script for environment detection
- [x] Configuration schema for ESP-DL export
- [x] Example configs for DS-CNN (memsafe-int8) and CNN1D (small-int8)

### In Progress
- [ ] BatchNorm folding pipeline for DS-CNN preprocessing
- [ ] Memory budget verification for DS-CNN with folded weights
- [ ] Toolchain setup (espdl, esp_ppq, ppq packages)
- [ ] ESP-DL runtime smoke test

### Blocked By
- BatchNorm folding implementation (pre-requisite for DS-CNN export)
- Toolchain installation (non-blocking for Phase 4.5)

## Key Files

```
swarm_sense/export/espdl/
├── espdl_probe.py              # Environment detection probe
├── espdl_config_schema.py      # YAML config validation
├── configs/
│   ├── dscnn_memsafe_int8_espdl.yaml
│   └── cnn1d_small_int8_espdl.yaml
└── README_phase4_4_v3.md       # (existing) Detailed feasibility info
```

## Relationship to Other Phases

- **Phase 4.4-v3 (current)**: Establish ESP-DL parallel route
- **Phase 4.5**: Windows integration proceeds on TFLM+ESP-NN mainline (NOT blocked)
- **Future**: ESP-DL benchmark comparison after Phase 4.5 complete

## Dependencies

### Pre-processing Required
1. BatchNorm folding for DS-CNN (transforms BatchNorm into conv biases)
2. Memory budget analysis against 512KB SRAM limit

### Toolchain (non-blocking)
1. esp_ppq package (for quantization)
2. espdl package (for ESP-DL export)
3. ppq package (may be required by esp_ppq)

## Notes

- ESP-DL route does NOT replace TFLM+ESP-NN
- DS-CNN with post-conv BatchNorm requires preprocessing before ESP-DL export
- CNN1D and MLP models are more naturally suited to ESP-DL (no BatchNorm)

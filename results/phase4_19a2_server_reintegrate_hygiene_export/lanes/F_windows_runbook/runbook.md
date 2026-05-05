# Phase 4.19B Windows NAS Candidate Board Profile Runbook

Artifact status: BLOCKED_EXPORT_PENDING

## Candidate: nas_cnn1d_32_2_5

Architecture:
- Conv1D ch=32, depth=2, kernel=5
- Input shape: [1, 100, 27]
- Classes: 12
- Trained on PAMAP2

Server evidence:
- Phase 4.18 val F1=0.6016 (single holdout)
- Phase 4.19a LOSO mean F1=0.6336 (8 folds × 3 seeds)

## Build commands

```bash
# Fetch the branch
git fetch origin
git checkout integration/phase4_19a2_server_reintegrate_hygiene_export

# Build with NAS candidate model
cd firmware/esp32s3_swarmsense
idf.py -B build_nas_cnn1d_32_2_5 \
  -DAUTOROE_MODEL_PROFILER_MODEL=NAS_CNN1D_32_2_5_INT8 \
  build

# Flash
idf.py -B build_nas_cnn1d_32_2_5 -p COM8 flash

# Monitor
idf.py -B build_nas_cnn1d_32_2_5 -p COM8 monitor
```

## Expected output

PASS requires ALL of:
- schema check PASS
- AllocateTensors PASS
- invoke_us reported (look for "invoke time:" or similar)
- arena_bytes reported (look for "arena" in output)
- free_heap present

NOT PASS (do not claim):
- build-only
- flash-only
- schema-only
- invoke without arena measurement

## Notes
- If build fails due to model not registered in CMakeLists.txt, add NAS_CNN1D_32_2_5_INT8 to AUTOROE_MODEL_PROFILER_MODEL options
- Int8 quantization requires TF 2.15.1 converted artifact; if TFLite is Float32 fallback, note that in results
- Artifact export is pending from Lane C — runbook written in advance for pipeline readiness

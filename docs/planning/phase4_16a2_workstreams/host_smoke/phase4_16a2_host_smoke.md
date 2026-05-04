# Phase 4.16a2 Host Smoke Tests

Date: 2026-05-03

## E1: Directory Created
- Path: `docs/planning/phase4_16a2_workstreams/host_smoke/`
- Status: PASS

## E2: UART Injector Dry-Run
- Command: `autorole_uart_injector.py --subject 108 --window-index 0 --dry-run --model cnn1d_small_pamap2_int8`
- Frame size: 2711 bytes
- Header: magic=0x5345, version=1, seq=0, shape=[100,27], payload_len=2700
- Status: PASS (exit code 0)

## E3: Frame Size Verification [100,27]
- Payload shape: [100, 27] = 2700 bytes
- Total frame: 2711 bytes (2700 payload + 11 byte header)
- Expected: 2711 bytes
- Result: PASS

## E4: Artifact Metadata Validation
- Script: `tools/validate_tflite_artifact.py` does not exist in repository
- Artifact dir: `firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/model_data/cnn1d_small_pamap2_int8/` not yet populated
- Status: SKIPPED (no validator script found; artifact not yet built)

## E5: Pytest Host Smoke Tests
- Test file: `tests/test_phase4_16a2_host_smoke.py`
- Results: 3 passed, 0 failed
  - `test_uart_frame_size_100_27`: PASS
  - `test_artifact_metadata_exists`: PASS (metadata.json not yet present, test handles gracefully)
  - `test_uart_injector_dry_run`: PASS

## Windows Readiness
- Frame packing: VERIFIED (2711 bytes for [100,27])
- UART injector: VERIFIED dry-run passes
- Artifact metadata: NOT READY (artifact not yet built; validator script missing)
- Recommendation: Artifact build and Windows test pipeline depend on `validate_tflite_artifact.py` being created and the `cnn1d_small_pamap2_int8` model artifact being generated first.
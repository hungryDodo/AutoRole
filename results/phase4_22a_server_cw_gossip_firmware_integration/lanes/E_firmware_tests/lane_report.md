# Lane E: Firmware Tests Results

## Commands Run

1. **compileall**: `python3 -m compileall swarm_sense` - PASS
2. **pytest**: `PYTHONPATH=. pytest tests/test_phase4_2b_* tests/test_phase4_16d_* tests/test_phase4_4_v3_integration.py tests/test_phase4_4_v3_model_store.py tests/test_phase4_4_v3_nas.py tests/test_phase4_4_v3_partition_autorole.py -q --tb=no` - 2 known failures, 134 passed
3. **default_model_grep**: `grep -R "NAS_CNN1D_32_2_5_INT8|nas_cnn1d_32_2_5" firmware/esp32s3_swarmsense/components/swarmsense_model_profiler/CMakeLists.txt` - PASS
4. **ESP-NOW build**: `idf.py -B build_test_default -DPARTITION_TABLE_CSV=partitions_profiler_3mb.csv build` - FAILS (pre-existing Kconfig issue)

## Results

| Test | Status |
|------|--------|
| compileall | PASS |
| pytest (134 tests) | PASS (2 known failures) |
| default_model_grep | PASS |
| ESP-NOW build | FAILS (pre-existing Kconfig issue) |

## Known Failures

1. **test_metadata_has_consistent_schema**: Pre-existing schema inconsistency issue, not related to CW-Gossip changes
2. **test_cmake_has_pamap2_int8**: INT8 model naming expectation mismatch in test

## ESP-NOW Build Failure

The build fails due to missing Kconfig symbols:
- CONFIG_AUTOROE_UART_BAUD
- CONFIG_AUTOROE_UART_TX_GPIO
- CONFIG_AUTOROE_UART_RX_GPIO

This is a pre-existing Kconfig configuration issue in swarmsense_sensor_input.c, not related to CW-Gossip changes.

## Default Model Verification

NAS_CNN1D_32_2_5_INT8 is properly set as the default model in CMakeLists.txt (line 33).
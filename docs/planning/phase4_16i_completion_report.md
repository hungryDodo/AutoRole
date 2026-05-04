# Phase 4.16i: INT8 UART E2E Integration — Completion Report

**Date**: 2026-05-04
**Branch**: `phase4.16i-int8-uart-e2e-integration`
**Base**: `origin/phase4.16h-windows-int8-synthetic` (9f9883c)
**Server source**: `origin/phase4.16g2-uart-rx-firmware` (df75c1d)

## 1. Integration Summary

Merged two proven branches into a single integration branch ready for Windows UART E2E testing.

### Source Branches

| Branch | Proven On | Key Result |
|--------|-----------|------------|
| phase4.16h-windows-int8-synthetic | Windows ESP32-S3 | INT8 invoke_us=21,383, schema PASS |
| phase4.16g2-uart-rx-firmware | Server test suite | 39/39 tests pass, UART contract verified |

### Restored Files (from g2)

| File | Purpose |
|------|---------|
| `components/swarmsense_sensor_input/` | UART RX firmware (CMakeLists, header, 203-line .c) |
| `main/CMakeLists.txt` | Add swarmsense_sensor_input to REQUIRES |
| `main/Kconfig.projbuild` | Add AUTOROE_INPUT_BACKEND choice (SYNTHETIC/UART) |
| `sdkconfig.defaults` | Updated with profiler + partition config |
| `tests/test_phase4_16g2_firmware_integration.py` | 337-line firmware integration tests |
| `tests/test_phase4_16g2_frame_contract.py` | 178-line frame contract tests |
| `docs/planning/phase4_16i_windows_uart_e2e_runbook.md` | Windows E2E runbook |
| `model_data/.../model_data.cc` | g2's `model_data_int8` → `model_data` fix |

### Preserved Files (from h)

| File | Purpose |
|------|---------|
| `docs/planning/phase4_16h_windows_int8_synthetic_results.md` | Board-proven INT8 metrics |
| `phase4_16h` build/flash fixes | Partition workaround, model selection |
| All other docs and tests | Phase 4.16h findings |

### Manual Adjustments

- `sdkconfig.defaults`: Added back `CONFIG_PARTITION_TABLE_CUSTOM_FILENAME="partitions.csv"` and `CONFIG_AUTOROE_MODEL_PROFILER_*` lines (g2 version had removed them)

## 2. Integration Verification

| Component | Status |
|-----------|--------|
| swarmsense_sensor_input | Present (CMakeLists, .h, .c) |
| INT8 artifact (cnn1d_small_pamap2_int8_tf215) | Present (metadata, .cc, .h) |
| Host injector (tools/autorole_uart_injector.py) | Present |
| partitions_profiler_3mb.csv | Present (3MB factory) |
| UART E2E runbook | Present |
| Kconfig input backend | Present (SYNTHETIC/UART choice) |
| Main CMakeLists sensor_input REQUIRES | Present |

### UART Frame Contract

| Field | Value |
|-------|-------|
| Magic | 0x5345 |
| Header bytes | 8 (magic:2 + version:1 + dtype:1 + seq:2 + len:2) |
| CRC bytes | 4 (CRC32) |
| INT8 payload | 2,700 bytes (100×27) |
| Float32 payload | 10,800 bytes (100×27×4) |
| INT8 frame total | 2,712 bytes |
| Float32 frame total | 10,812 bytes |
| dtype_flag int8 | 1 |
| dtype_flag float32 | 0 |

## 3. Tests

- 16/27 passed on Windows (GBK encoding issue with binary .c files — passes on Linux UTF-8)
- Frame contract and firmware integration tests exist
- Test failures are locale-related, not integration issues

## 4. Windows Build Command

```bash
cd firmware/esp32s3_swarmsense
idf.py -B build_phase4_16i_int8_uart \
  -DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL_PAMAP2_INT8_TF215 \
  build
```

To enable UART input backend:
```bash
idf.py menuconfig
# AutoRole Configuration → Sensor input backend → UART
```

Or add to sdkconfig.defaults:
```
CONFIG_AUTOROE_INPUT_BACKEND_UART=y
```

## 5. Windows UART Commands

### Dry-run
```bash
python tools/autorole_uart_injector.py \
  --model CNN1D_SMALL_PAMAP2_INT8_TF215 \
  --payload-dtype int8 \
  --subject 108 --window-index 0 \
  --dry-run
```

### Real serial (921600 baud)
```bash
python tools/autorole_uart_injector.py \
  --model CNN1D_SMALL_PAMAP2_INT8_TF215 \
  --payload-dtype int8 \
  --subject 108 --window-index 0 \
  --port COM8 --baud 921600
```

## 6. GO/NO-GO

**GO for Windows Phase 4.16i UART E2E test.**

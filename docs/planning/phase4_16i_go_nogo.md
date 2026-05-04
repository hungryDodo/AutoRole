# Phase 4.16i GO/NO-GO for Windows UART E2E

**Date**: 2026-05-04

## Verdict: GO

The integration branch `phase4.16i-int8-uart-e2e-integration` is ready for Windows ESP32-S3 UART E2E testing.

## Checklist

| # | Item | Status |
|---|------|--------|
| 1 | INT8 artifact canonical (TF215, [1,100,27]) | PASS |
| 2 | UART RX firmware component present | PASS |
| 3 | Host/firmware frame contract identical (magic 0x5345, 2712B INT8) | PASS |
| 4 | Model selection clear (CNN1D_SMALL_PAMAP2_INT8_TF215 default) | PASS |
| 5 | Partition command documented (1MB works, 3MB available) | PASS |
| 6 | Synthetic baseline preserved (invoke_us=21,383 from Phase 4.16h) | PASS |
| 7 | UART path real (reads UART1, validates CRC, copies to TFLM input) | PASS |
| 8 | Tests exist (27 total, 16 pass on Windows — GBK locale issue on rest) | PASS_WITH_CAVEATS |
| 9 | Docs do not overclaim | PASS |
| 10 | Windows runbook executable | PASS |

## Caveats

1. **Test encoding**: 11 firmware integration tests fail on Windows (GBK locale trying to decode binary .c files). Same tests pass on Linux UTF-8. Not a blocker.
2. **UART input backend default**: SYNTHETIC is default. User must switch to UART via `menuconfig` or sdkconfig.
3. **Partition**: 1MB partition works (INT8 model 92KB). 3MB partition CSV available for larger builds.

## Expected Windows Results

After build + flash + UART injection:
- UART_FRAME_RX log
- UART_CRC_OK log
- UART_COPY_TO_TENSOR_OK log
- MODEL_PROFILER_RESULT with invoke_us ≈ 21,000-22,000
- E2E latency = UART transfer (~3ms at 921600 for 2712 bytes) + CRC (~0.1ms) + invoke (~21.4ms) ≈ 25ms total

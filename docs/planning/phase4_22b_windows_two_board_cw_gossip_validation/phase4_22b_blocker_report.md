# Phase 4.22B Blocker Report

## Root Cause
app_main.c uses  (existence check) instead of  (value check). When Kconfig sets , the macro is still defined, so UART task code compiles, creates uart_rx task with insufficient stack/invalid config, causing stack overflow boot loop.

## Fix Required
Change  to  in app_main.c lines 29 and 74.

## Impact
- Both sender and receiver boards reboot continuously
- ESP-NOW never initializes
- CW-Gossip cannot be tested
- MODEL_PROFILER runs before crash (23778 us confirmed)

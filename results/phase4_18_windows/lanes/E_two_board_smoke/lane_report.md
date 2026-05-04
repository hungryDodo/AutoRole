# Lane E Two-Board Smoke (Attempt 1)
Status: FAIL
- Both boards booted and confirmed roles (SENDER on COM8, RECEIVER on COM11)
- Model profiler: invoke_us=21382 (21.4ms) on both boards — matches baseline
- Board MACs: SENDER=50:78:7D:14:49:CC, RECEIVER=30:ED:A0:AB:A1:84
- Stack overflow in uart_rx task — UART backend was enabled but no hardware connected
- ESP-NOW transport did NOT start
- Root cause: sdkconfig had CONFIG_AUTOROE_INPUT_BACKEND_UART=y (needed for compilation fix)
- Sensor input source now properly guarded — rebuilding with SYNTHETIC backend

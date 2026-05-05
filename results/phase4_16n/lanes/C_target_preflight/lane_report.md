# Lane C Target Preflight

Status: PASS (build only)

Target firmware built with UART backend:
- Build: swarmsense.bin (1,043,328 bytes)
- UART backend: enabled (sdkconfig modified to set CONFIG_AUTOROE_INPUT_BACKEND_UART=y)
- Model: CNN1D_SMALL_PAMAP2_INT8_TF215

Flash not attempted — COM8 lock not acquired, no monitor run.

PASS for build; full preflight would require flash + UART_TASK_START monitor verification.

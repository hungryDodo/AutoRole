# Phase 4.16m Claim Boundary

Safe:
- INT8 CNN1D PAMAP2 synthetic invoke works on ESP32-S3.
- Synthetic invoke_us is about 21.4 ms.
- UART backend boots and UART_TASK_START was confirmed in Phase 4.16l.
- Host injector can generate INT8 2712-byte frames.

Not safe:
- Real UART E2E attempted.
- UART CRC passes on hardware.
- Host window reaches TFLM input over external adapter.
- E2E latency.
- Accuracy on board.
- Multi-node.
- Energy savings.

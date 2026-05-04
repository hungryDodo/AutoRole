# Overclaim Rules

Allowed:
- Board-proven INT8 synthetic latency.
- Server-side simulation results if labeled simulation.
- Code checkpoint if clearly labeled.

Forbidden:
- UART E2E PASS without UART_CRC_OK + UART_COPY_TO_TENSOR_OK + UART_INVOKE_DONE.
- Multi-node board claim without board logs.
- Energy claim without power measurement.
- Role differentiation claim without direct validated pipeline.

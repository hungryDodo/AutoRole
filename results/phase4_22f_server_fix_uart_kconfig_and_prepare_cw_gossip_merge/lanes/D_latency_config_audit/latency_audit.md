# Phase 4.22f Latency Audit

## Known Values
| Metric | Value |
|--------|-------|
| Mainline production default invoke_us | ~23,798 |
| Phase 4.22D CW-Gossip Windows invoke_us | ~29,272 |
| Delta | +5,474 (+23%) |

## Root Cause Analysis (Likely)

The most likely cause is UART task overhead from intermittent UART backend enablement:
- When CONFIG_AUTOROE_INPUT_BACKEND_UART=y, the uart_rx_task starts
- uart_rx_task competes for CPU with model invoke task
- In ESP-NOW mode with UART accidentally enabled, this causes priority inversion

## Other Possible Causes
1. Different sdkconfig due to stale build directory
2. Extra WiFi/ESP-NOW activity during model invoke (ENERGY_MARK logging)
3. UART task priority inversion

## Resolution
After fixing Kconfig defaults (UART=n by default), rebuild and re-test on Windows.

## Recommended A/B Test
1. Build default firmware from this branch
2. Run latency test: should return to ~23,800 us
3. Compare with Phase 4.20D baseline

## Configuration Status
- Default model: NAS_CNN1D_32_2_5_INT8 (unchanged)
- Arena size: 65536 bytes (unchanged)
- UART default: disabled (fixed in this phase)

## sdkconfig.defaults Settings (this branch)
- CONFIG_AUTOROE_MODEL_PROFILER_ARENA_BYTES=65536
- CONFIG_AUTOROE_INPUT_BACKEND_UART=n (confirmed fixed)
- CONFIG_AUTOROE_UART_PORT_NUM=1
- CONFIG_AUTOROE_UART_RX_GPIO=18
- CONFIG_AUTOROE_UART_TX_GPIO=17
- CONFIG_AUTOROE_UART_BAUD=921600
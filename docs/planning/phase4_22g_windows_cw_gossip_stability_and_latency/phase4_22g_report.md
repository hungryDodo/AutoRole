# Phase 4.22G: CW-Gossip Stability + Latency

## UART Default: **FIXED**
Root cause: project-level sdkconfig had .
Fixed to .
No UART_TASK_START, no stack overflow, no reboot loop.

## Latency

| Build | invoke_us |
|-------|-----------|
| Default | 29,287 |
| CW-Gossip | 29,293 |

Delta: +6 us (negligible)

## CW-Gossip Two-Board Smoke
| Marker | Count |
|--------|-------|
| CW_GOSSIP_SEND | 30 |
| CW_GOSSIP_RECV | 30 |
| CW_GOSSIP_UPDATE | 1 |
| CW_GOSSIP_DECISION | 30 |

0 errors, 0 ret=-3, clean boots.
CW-Gossip PAPER_READY on real ESP32-S3 two-board hardware.

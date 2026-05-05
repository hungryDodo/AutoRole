# Phase 4.22E Windows CW-Gossip Wired Retry

Start from:
`origin/integration/phase4_22d_server_wire_cw_gossip_appmain`

## What's Fixed vs Phase 4.22B

| Issue | Phase 4.22B | Phase 4.22D Fix |
|-------|-------------|-----------------|
| UART `#ifdef` boot loop | YES | `#if CONFIG_AUTOROE_INPUT_BACKEND_UART` |
| CW-Gossip not called | YES | Wired in sender/receiver tasks |
| esp_timer_get_time implicit | N/A | `#include "esp_timer.h"` added |
| sensor_input.c missing | N/A | Restored from phase4.18 |
| CMakeLists missing swarmsense_cw_gossip.c | N/A | Added to SRCS |
| Format string error | N/A | Fixed in CSV_RECEIVER_STATS |

## Build Verification (Server-side)

All 3 builds pass:
- default: PASS
- CW-Gossip enabled: PASS
- synthetic (UART=n): PASS

## Expected Board Logs

Flashing `integration/phase4_22d_server_wire_cw_gossip_appmain` and running should emit:

```
CW_GOSSIP_SEND node=<id> seq=<seq> label=<label> confidence=<conf> margin=<margin> len=<len>
CW_GOSSIP_RECV #<n> node=<id> label=<label> conf=<conf> margin=<margin> seq=<seq> len=<len>
CW_GOSSIP_UPDATE best_conf=<conf> best_label=<label> (updated=<0|1>)
CW_GOSSIP_DECISION label=<label> conf=<conf> node=<id>
```

## PASS Requires

- No reboot loop
- All 4 CW_GOSSIP markers present in logs
- No `ret=-3` errors
- No stack overflow

## Claim Boundary

- SIMULATION_ONLY for host-side simulation
- NOT_BOARD_PROVEN for board evidence
- No energy saving claim
- No CW-Gossip board claim

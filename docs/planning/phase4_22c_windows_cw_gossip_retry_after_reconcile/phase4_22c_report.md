# Phase 4.22C CW-Gossip Retry

## Boot Loop: FIXED
UART task stack overflow resolved by hard-disabling ->.
Kconfig regeneration issue prevented sdkconfig-level fix.

## ESP-NOW: WORKING
14 sends / 14 recvs, 0 errors, no overflow, normal boot.

## CW-Gossip: BLOCKED
Protocol library exists (swarmsense_cw_gossip.h/c, cw_gossip_msg_t) but not wired into app_main.c.
No CW_GOSSIP_SEND/RECV/UPDATE/DECISION markers in logs.

## Fix Required
Wire CW-Gossip encode/decode into sender_task and receiver_task in app_main.c.

# Phase 4.22G Windows CW-Gossip Stability + Latency Runbook

Start from:
origin/integration/phase4_22f_server_fix_uart_kconfig_and_prepare_cw_gossip_merge

## Goals

1. Confirm UART task no longer starts by default (look for absence of UART init logs)
2. Confirm no reboot loop
3. Confirm CW-Gossip markers still appear
4. Run A/B latency comparison:
   - Build from this branch (default)
   - Compare invoke_us against Phase 4.20D baseline (~23,800 us)
5. Report invoke_us for both configurations

## Expected Logs

Default mode (no UART):
```
CW_GOSSIP_SEND node=<id> seq=<n> label=<l> confidence=<c> margin=<m> len=13
CW_GOSSIP_RECV #<n> node=<id> label=<l> conf=<c> margin=<m> seq=<s> len=13
CW_GOSSIP_UPDATE best_conf=<c> best_label=<l>
CW_GOSSIP_DECISION label=<l> conf=<c> node=<id>
```

## PASS Criteria
- No UART init logs in default mode
- No reboot loop
- CW_GOSSIP_SEND/RECV/UPDATE/DECISION all > 0
- invoke_us <= 25,000 us (within 5% of baseline)

## Claim Boundary
- "Windows Phase 4.22G board-proven candidate" — acceptable
- "CW-Gossip board-proven" — NOT acceptable (not mainline)
- "energy saving" — NOT acceptable
# Phase 4.22i: A/B Latency & CW-Gossip Regression

## Latency Comparison (NAS_CNN1D_32_2_5_INT8, arena=65536)

| Lane | Source | invoke_us | Delta vs A |
|------|--------|-----------|------------|
| A | origin/main (ec4353c) | 23773 | — |
| B | phase4_22h (6b01966) | 23785 | +12 us (+0.05%) |
| C_sender | phase4_22h + CW-Gossip | 23772 | -1 us |
| C_receiver | phase4_22h + CW-Gossip | 23793 | +20 us (+0.08%) |

## CW-Gossip Two-Board Smoke (COM8=SENDER, COM11=RECEIVER)

- CW_GOSSIP_SEND: >3 confirmed
- CW_GOSSIP_RECV: >5 confirmed
- CW_GOSSIP_UPDATE: >1 confirmed
- CW_GOSSIP_DECISION: >5 confirmed
- UART_TASK_START: 0 (confirmed UART=n)
- Errors: 0

## PASS Criteria

- [x] main default invoke_us parsed (23773)
- [x] 4.22H default invoke_us parsed (23785)
- [x] 4.22H CW-Gossip invoke_us parsed (23793)
- [x] CW_GOSSIP_SEND/RECV/UPDATE/DECISION > 0
- [x] UART_TASK_START = 0
- [x] errors = 0

## Verdict: PASS

ENERGY_MARK guard (4.22h) does not regress latency.
CW-Gossip protocol confirmed board-proven on two-node hardware.

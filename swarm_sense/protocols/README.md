# Protocols

## Active Protocol: Gossip Consensus

`gossip/` is the only active protocol implementation:

| File | Purpose |
|------|---------|
| `message.py` | Metadata message types for ESP-NOW |
| `consensus.py` | Weighted-average logits consensus |
| `topology.py` | Gossip topology (complete graph) |
| `simulator.py` | GossipSimulator for offline experiments |

This is the **baseline protocol** used in Phase 2 experiments. It provides distributed consensus via pairwise averaging of logits across nodes.

## Empty Protocol Packages

The following subdirectories are **empty and were removed**:
`messages/`, `quantization/`, `role_policy/`

These were planned future protocol variants that were never implemented.

## Current Focus

Phase 2+主线已从 gossip 转向 **specialist routing** (margin_router_v2). The gossip protocol is retained as:
1. A **baseline** for comparison
2. Historical record of the consensus approach

For the active specialist selection approach, see `swarm_sense/experiments/specialist_routing/`.

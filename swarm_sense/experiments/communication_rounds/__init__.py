"""Phase 2.11: Communication Rounds Simulation.

Studies B/R tradeoff — how communication rounds R and bit budget B affect
fusion F1 in decentralized gossip consensus.

Extends Phase 2.10's one-shot late fusion (R=0) to R-round multi-hop
communication via gossip protocol.

Key design decisions for pilot:
- Gossip simulation is implemented inline (protocol-design-agent's simulator.py
  not yet available). See TODO comment in run.py.
- Messages_per_round calculation follows topology.edges_per_round (undirected).
- R=0 baseline: no gossip, use Phase 2.10-style one-shot fusion results as reference.
- R>0: run R rounds of gossip with local consensus update at each node.

CLI usage:
    python -m swarm_sense.experiments.communication_rounds.run \\
        --config swarm_sense/experiments/configs/phase2_11_comm_rounds.yaml \\
        --out /tmp/phase2_11_comm_rounds --execute

Or with individual args:
    python -m swarm_sense.experiments.communication_rounds.run \\
        --data /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz \\
        --model dscnn --num-nodes 3 --epochs 3 \\
        --representations label_only,topk_logits,full_logits \\
        --bits 8 --top-k 1 \\
        --rounds 0,1,2,4,8 \\
        --topologies line,ring,full \\
        --out /tmp/phase2_11_comm_rounds --execute
"""
from __future__ import annotations

__all__ = []
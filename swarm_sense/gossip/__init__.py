"""CW-Gossip Protocol Implementation.

Consensus-Weight Gossip with Role-Aware Mixing for distributed node consensus.
"""

from swarm_sense.gossip.cw_gossip import CWGossipProtocol, NodeState
from swarm_sense.gossip.convergence_analysis import (
    spectral_gap,
    theoretical_convergence_bound,
    quantization_error_bound,
)

__all__ = [
    "CWGossipProtocol",
    "NodeState",
    "spectral_gap",
    "theoretical_convergence_bound",
    "quantization_error_bound",
]

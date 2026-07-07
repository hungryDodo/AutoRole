"""CW-Gossip Protocol Implementation.

Consensus-Weight Gossip with Role-Aware Mixing for distributed node consensus.
"""

from swarm_sense.gossip.cw_gossip import CWGossipProtocol
from swarm_sense.gossip.convergence_analysis import (
    compute_spectral_gap,
    theoretical_convergence_bound,
    quantization_error_bound,
    analyze_topology,
)

__all__ = [
    "CWGossipProtocol",
    "compute_spectral_gap",
    "theoretical_convergence_bound",
    "quantization_error_bound",
    "analyze_topology",
]
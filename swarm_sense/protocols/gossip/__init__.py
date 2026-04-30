"""Gossip/consensus protocol for R-round decentralized HAR.

This module implements the communication protocol for multi-round gossip
consensus in swarm robotics HAR scenarios.

Topologies:
    - FullTopology: all-to-all connectivity
    - RingTopology: circular neighbor connections
    - LineTopology: linear chain
    - StarTopology: hub-and-spoke

Representations:
    - label_only: minimal bandwidth (ceil(log2(num_classes)) bits)
    - topk_logits: k * (ceil(log2(num_classes)) + 32) bits
    - full_logits: num_classes * 32 bits

Usage:
    >>> from swarm_sense.protocols.gossip import GossipSimulator
    >>> sim = GossipSimulator(num_nodes=3, num_classes=6, ...)
    >>> sim.set_node_data(0, label=labels, logits=logits)
    >>> result = sim.run()
"""
from .topology import Topology, get_topology, list_topologies
from .message import GossipMessage, LabelOnlyMessage, TopKLogitsMessage, FullLogitsMessage, message_bits
from .consensus import (
    majority_label_consensus,
    average_logits_consensus,
    weighted_average_consensus,
    topk_fusion_consensus,
)
from .simulator import GossipSimulator, NodeState, SimulationResult

__all__ = [
    "Topology",
    "get_topology",
    "list_topologies",
    "GossipMessage",
    "LabelOnlyMessage",
    "TopKLogitsMessage",
    "FullLogitsMessage",
    "message_bits",
    "majority_label_consensus",
    "average_logits_consensus",
    "weighted_average_consensus",
    "topk_fusion_consensus",
    "GossipSimulator",
    "NodeState",
    "SimulationResult",
]

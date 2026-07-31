from __future__ import annotations

import torch

from autorole.graph.topology import Topology, named_topology


def policy_topology_from_config(data, cfg: dict) -> Topology | None:
    """Resolve an algorithmic graph without rewriting dataset geometry provenance."""

    graph = cfg.get("graph", {})
    kind = str(graph.get("policy_topology", "dataset"))
    if kind == "dataset":
        return None
    node_count = len(data.node_ids)
    if node_count < 2:
        raise ValueError("named policy topology requires at least two nodes")
    max_neighbors = min(int(graph.get("max_neighbors", node_count - 1)), node_count - 1)
    return named_topology(
        node_count,
        kind,
        max_neighbors=max(max_neighbors, 1),
        seed=int(graph.get("policy_topology_seed", cfg.get("seed", 0))),
    )


def route_neighbor_messages(
    outgoing: torch.Tensor,
    data,
    slots: int,
    meta_dim: int,
    topology: Topology | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, node_count, message_dim = outgoing.shape
    messages = torch.zeros(
        batch,
        node_count,
        slots,
        message_dim,
        dtype=outgoing.dtype,
        device=outgoing.device,
    )
    metadata = torch.zeros(
        batch,
        node_count,
        slots,
        meta_dim,
        dtype=outgoing.dtype,
        device=outgoing.device,
    )
    next_slot = [0] * node_count
    if topology is None:
        if data.edge_index is None:
            return messages, metadata
        edges = [
            (int(source), int(destination), edge_index)
            for edge_index, (source, destination) in enumerate(data.edge_index.T)
        ]
    else:
        if topology.num_nodes != node_count:
            raise ValueError("policy topology node count does not match outgoing messages")
        edges = [
            (int(source), destination, None)
            for destination in range(node_count)
            for source in topology.neighbors[destination]
            if int(source) >= 0
        ]
    weights = data.edge_weight
    for source, destination, edge_index in edges:
        if not (0 <= source < node_count and 0 <= destination < node_count):
            continue
        slot = next_slot[destination]
        if slot >= slots:
            continue
        messages[:, destination, slot] = outgoing[:, source]
        metadata[:, destination, slot, 0] = 1.0
        if meta_dim > 2:
            weight = (
                1.0
                if weights is None or edge_index is None
                else float(weights[edge_index])
            )
            metadata[:, destination, slot, 2] = min(max(weight, 0.0), 1.0)
        if meta_dim > 3:
            metadata[:, destination, slot, 3] = float(slot + 1) / max(slots, 1)
        next_slot[destination] += 1
    return messages, metadata


__all__ = ["policy_topology_from_config", "route_neighbor_messages"]

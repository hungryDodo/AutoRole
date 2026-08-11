from __future__ import annotations

import torch

from autorole.graph.topology import Topology, named_topology
from autorole.models.quant import Q7_SCALE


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
    *,
    link_quality_mode: str = "firmware_constant",
    simulation_only: bool = False,
    sender_active: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if meta_dim < 4:
        raise ValueError("deployable mailbox routing requires at least four metadata values")
    if link_quality_mode not in {"firmware_constant", "edge_weight"}:
        raise ValueError(f"unknown link quality mode: {link_quality_mode}")
    if link_quality_mode == "edge_weight" and not simulation_only:
        raise ValueError("edge_weight link quality is simulation-only")
    batch, node_count, message_dim = outgoing.shape
    if sender_active is not None:
        if sender_active.shape != (batch, node_count):
            raise ValueError("sender_active must have shape [batch, nodes]")
        sender_active = sender_active.to(device=outgoing.device, dtype=outgoing.dtype)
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
    metadata[..., 2] = 127.0 * Q7_SCALE
    for slot in range(slots):
        metadata[..., slot, 3] = ((slot + 1) * 127 // max(slots, 1)) * Q7_SCALE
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
    edges.sort(key=lambda item: (item[1], item[0]))
    weights = data.edge_weight
    for source, destination, edge_index in edges:
        if not (0 <= source < node_count and 0 <= destination < node_count):
            continue
        slot = next_slot[destination]
        if slot >= slots:
            continue
        active = (
            torch.ones(batch, device=outgoing.device, dtype=outgoing.dtype)
            if sender_active is None
            else sender_active[:, source]
        )
        messages[:, destination, slot] = outgoing[:, source] * active.unsqueeze(-1)
        metadata[:, destination, slot, 0] = active * (127.0 * Q7_SCALE)
        if link_quality_mode == "edge_weight":
            weight = (
                1.0
                if weights is None or edge_index is None
                else float(weights[edge_index])
            )
            metadata[:, destination, slot, 2] = min(max(weight, 0.0), 1.0)
        next_slot[destination] += 1
    return messages, metadata


__all__ = ["policy_topology_from_config", "route_neighbor_messages"]

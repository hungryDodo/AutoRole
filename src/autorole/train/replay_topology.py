"""Configurable real, virtual and whole-episode hybrid replay topologies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from autorole.data.types import SensorGraphData
from autorole.graph.regimes import RealTopology, TopologyRegime, VIRTUAL_FAMILIES
from autorole.graph.topology import Topology, named_topology


REPLAY_TOPOLOGY_MODES = frozenset({"static", "real", "seeded_virtual", "episode_hybrid"})


def has_explicit_real_topology(data: SensorGraphData) -> bool:
    """Return whether edges are dataset-derived rather than seeded virtual.

    ``real`` is retained as the CLI regime name; this predicate does not imply a
    measured radio trace. Manifests carry ``topology_evidence_class`` to make that
    distinction explicit.
    """
    if data.edge_index is None or data.edge_index.shape[1] == 0:
        return False
    provenance = str(data.metadata.get("graph_provenance", "")).strip().lower()
    claim = str(data.metadata.get("topology_claim", "")).strip().lower()
    if not provenance or provenance in {"absent", "none", "unknown"}:
        return False
    if provenance.startswith(("seeded_virtual", "virtual")):
        return False
    if "not_physical" in claim or "not physical" in claim:
        return False
    return True


@dataclass(frozen=True)
class ReplayTopologySpec:
    mode: str = "static"
    static_family: str = "ring"
    topology_seed: int = 23
    train_families: tuple[str, ...] = ("ring", "random_connected")
    held_out_families: tuple[str, ...] = ("line",)
    virtual_probability: float = 0.5
    extra_edge_probability: float = 0.25

    def validate(self) -> None:
        if self.mode not in REPLAY_TOPOLOGY_MODES:
            raise ValueError(f"topology mode must be one of {sorted(REPLAY_TOPOLOGY_MODES)}")
        if self.static_family not in VIRTUAL_FAMILIES:
            raise ValueError(f"unknown static topology family: {self.static_family}")
        if self.topology_seed < 0:
            raise ValueError("topology_seed must be non-negative")
        if not 0.0 <= self.virtual_probability <= 1.0:
            raise ValueError("virtual_probability must be in [0, 1]")
        if not 0.0 <= self.extra_edge_probability <= 1.0:
            raise ValueError("extra_edge_probability must be in [0, 1]")
        if self.mode in {"seeded_virtual", "episode_hybrid"} and not self.train_families:
            raise ValueError("virtual topology modes require train_families")
        unknown = set((*self.train_families, *self.held_out_families)) - VIRTUAL_FAMILIES
        if unknown:
            raise ValueError(f"unknown replay topology families: {sorted(unknown)}")
        overlap = set(self.train_families) & set(self.held_out_families)
        if overlap:
            raise ValueError(f"held-out topology families leak into training: {sorted(overlap)}")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _real_topology(
    data: SensorGraphData,
    *,
    max_neighbors: int,
) -> RealTopology:
    if data.edge_index is None or data.edge_index.shape[1] == 0:
        raise ValueError("real/hybrid replay topology requires dataset edge_index provenance")
    edges = np.asarray(data.edge_index, dtype=np.int64)
    valid = (
        (edges[0] >= 0)
        & (edges[0] < data.x.shape[1])
        & (edges[1] >= 0)
        & (edges[1] < data.x.shape[1])
    )
    if not np.all(valid):
        raise ValueError("dataset graph contains an out-of-range endpoint")
    if np.any(edges[0] == edges[1]):
        raise ValueError("dataset graph contains a self-loop")
    pairs = [tuple(int(value) for value in edge) for edge in edges.T]
    if len(pairs) != len(set(pairs)):
        raise ValueError("dataset graph contains duplicate directed edges")
    indegree = np.bincount(edges[1, valid], minlength=data.x.shape[1])
    if indegree.size and int(indegree.max()) > max_neighbors:
        raise ValueError(
            "dataset graph exceeds graph.max_neighbors; refusing to truncate real provenance"
        )
    provenance = {
        "dataset": str(data.metadata.get("dataset", "unknown")),
        "graph_provenance": str(
            data.metadata.get("graph_provenance", "processed_sensor_graph.edge_index")
        ),
        "graph_mode": str(data.metadata.get("graph_mode", "unspecified")),
        "topology_claim": str(data.metadata.get("topology_claim", "unspecified")),
        "topology_evidence_class": str(
            data.metadata.get("topology_evidence_class", "dataset_nonvirtual")
        ),
        "node_count": int(data.x.shape[1]),
        "edge_count": int(edges.shape[1]),
    }
    return RealTopology.from_edge_index(
        edges,
        num_nodes=int(data.x.shape[1]),
        max_neighbors=max_neighbors,
        edge_weight=data.edge_weight,
        family=str(data.metadata.get("topology_evidence_class", "dataset_nonvirtual")),
        provenance=provenance,
    )


def resolve_replay_topologies(
    data: SensorGraphData,
    cfg: dict,
    spec: ReplayTopologySpec,
) -> tuple[Topology, TopologyRegime | None]:
    """Resolve a physical graph and optional per-episode policy-graph regime."""
    spec.validate()
    node_count = int(data.x.shape[1])
    if node_count < 2:
        raise ValueError("replay topology regimes require at least two nodes")
    max_neighbors = min(int(cfg["graph"]["max_neighbors"]), node_count - 1)
    if max_neighbors <= 0:
        raise ValueError("graph.max_neighbors must be positive")
    if spec.mode == "static":
        fallback = named_topology(
            node_count,
            spec.static_family,
            max_neighbors=max_neighbors,
            seed=spec.topology_seed,
            extra_edge_prob=spec.extra_edge_probability,
        )
        return fallback, None

    real = None
    if has_explicit_real_topology(data):
        real = _real_topology(data, max_neighbors=max_neighbors)

    if spec.mode == "real":
        if real is None:
            raise ValueError(
                "real replay topology requires non-empty dataset edges with explicit "
                "non-virtual graph provenance"
            )
        return real.topology, TopologyRegime.real(real, selection_seed=spec.topology_seed)
    if spec.mode == "seeded_virtual":
        physical = real.topology if real is not None else named_topology(
            node_count,
            spec.static_family,
            max_neighbors=max_neighbors,
            seed=spec.topology_seed,
            extra_edge_prob=spec.extra_edge_probability,
        )
        regime = TopologyRegime.seeded_virtual(
            num_nodes=node_count,
            max_neighbors=max_neighbors,
            train_families=spec.train_families,
            held_out_families=spec.held_out_families,
            selection_seed=spec.topology_seed,
            extra_edge_probability=spec.extra_edge_probability,
        )
        return physical, regime
    if real is None:
        raise ValueError("episode_hybrid requires a non-empty dataset real graph")
    regime = TopologyRegime.episode_hybrid(
        real,
        num_nodes=node_count,
        max_neighbors=max_neighbors,
        train_families=spec.train_families,
        held_out_families=spec.held_out_families,
        selection_seed=spec.topology_seed,
        virtual_probability=spec.virtual_probability,
        extra_edge_probability=spec.extra_edge_probability,
    )
    return real.topology, regime


__all__ = [
    "REPLAY_TOPOLOGY_MODES",
    "ReplayTopologySpec",
    "has_explicit_real_topology",
    "resolve_replay_topologies",
]

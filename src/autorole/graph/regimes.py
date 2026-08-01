"""Deterministic, provenance-carrying topology regimes for replay episodes.

The hybrid regime selects one complete source graph for an episode.  It never
combines measured and generated edges, so downstream results retain an auditable
real-versus-virtual boundary.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
from typing import Any, Mapping, Sequence

import numpy as np

from autorole.graph.topology import (
    Topology,
    edge_index_to_topology,
    is_connected,
    named_topology,
)


REGIME_SCHEMA = "autorole.topology-regime.v1"
EDGE_INDEX_DIRECTION = (
    "edge_index[0]=source;edge_index[1]=destination;"
    "topology.neighbors[destination]=source"
)
VIRTUAL_FAMILIES = frozenset(
    {"line", "star", "ring", "mesh", "random_connected"}
)
_SPLIT_CODES = {"train": 0x74726169, "val": 0x76616C, "test": 0x74657374}


def _family_name(value: str, *, field_name: str = "family") -> str:
    family = str(value).strip()
    if not family:
        raise ValueError(f"{field_name} must be non-empty")
    return family


def _families(values: Sequence[str], *, field_name: str) -> tuple[str, ...]:
    normalized = {
        _family_name(value, field_name=field_name)
        for value in values
    }
    return tuple(sorted(normalized))


def _copy_topology(topology: Topology) -> Topology:
    neighbors = np.asarray(topology.neighbors, dtype=np.int32)
    distances = np.asarray(topology.distances, dtype=np.float32)
    if neighbors.ndim != 2 or distances.shape != neighbors.shape:
        raise ValueError("topology neighbors/distances must share a two-dimensional shape")
    node_count = int(neighbors.shape[0])
    if node_count <= 0:
        raise ValueError("topology must contain at least one node")
    if np.any(neighbors < -1) or np.any(neighbors >= node_count):
        raise ValueError("topology contains an out-of-range neighbor")
    populated = neighbors >= 0
    if np.any(~np.isfinite(distances[populated])) or np.any(distances[populated] < 0):
        raise ValueError("populated topology slots require finite non-negative distances")
    if np.any(np.isfinite(distances[~populated])):
        raise ValueError("empty topology slots must have infinite distance")
    neighbors = np.ascontiguousarray(neighbors.copy())
    distances = np.ascontiguousarray(distances.copy())
    neighbors.setflags(write=False)
    distances.setflags(write=False)
    return Topology(neighbors=neighbors, distances=distances)


def topology_sha256(topology: Topology) -> str:
    """Hash the receiver-row graph representation and its direction contract."""

    checked = _copy_topology(topology)
    digest = hashlib.sha256()
    digest.update(b"autorole.topology.v1\0")
    digest.update(EDGE_INDEX_DIRECTION.encode("utf-8"))
    for array, dtype in (
        (checked.neighbors, np.dtype("<i4")),
        (checked.distances, np.dtype("<f4")),
    ):
        canonical = np.ascontiguousarray(array, dtype=dtype)
        digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes())
        digest.update(canonical.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class RealTopology:
    """A measured or dataset graph with explicit source provenance."""

    topology: Topology
    family: str
    provenance: Mapping[str, Any]
    graph_hash: str = field(init=False)

    def __post_init__(self) -> None:
        family = _family_name(self.family)
        if not isinstance(self.provenance, Mapping) or not self.provenance:
            raise ValueError("real topology requires non-empty source provenance")
        topology = _copy_topology(self.topology)
        provenance = deepcopy(dict(self.provenance))
        provenance["direction_contract"] = EDGE_INDEX_DIRECTION
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "topology", topology)
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(self, "graph_hash", topology_sha256(topology))

    @classmethod
    def from_edge_index(
        cls,
        edge_index: np.ndarray,
        *,
        num_nodes: int,
        max_neighbors: int,
        family: str,
        provenance: Mapping[str, Any],
        edge_weight: np.ndarray | None = None,
    ) -> "RealTopology":
        """Build from directed ``source -> destination`` edge-index columns."""

        topology = edge_index_to_topology(
            edge_index,
            num_nodes=num_nodes,
            max_neighbors=max_neighbors,
            edge_weight=edge_weight,
        )
        return cls(topology=topology, family=family, provenance=provenance)


@dataclass(frozen=True)
class EpisodeTopology:
    """One fully resolved graph selection and its reproducibility manifest."""

    topology: Topology
    regime: str
    origin: str
    family: str
    seed: int | None
    episode: int
    split: str
    graph_hash: str
    provenance: Mapping[str, Any]

    def __post_init__(self) -> None:
        topology = _copy_topology(self.topology)
        actual_hash = topology_sha256(topology)
        if self.graph_hash != actual_hash:
            raise ValueError("episode graph hash does not match topology contents")
        object.__setattr__(self, "topology", topology)
        object.__setattr__(self, "provenance", deepcopy(dict(self.provenance)))

    def manifest(self) -> dict[str, Any]:
        return {
            "schema": REGIME_SCHEMA,
            "regime": self.regime,
            "origin": self.origin,
            "family": self.family,
            "seed": self.seed,
            "episode": self.episode,
            "split": self.split,
            "graph_hash": self.graph_hash,
            "provenance": deepcopy(dict(self.provenance)),
        }


class TopologyRegime:
    """Resolve real, seeded-virtual, or whole-episode hybrid graphs."""

    def __init__(
        self,
        *,
        kind: str,
        selection_seed: int,
        real: RealTopology | None = None,
        num_nodes: int | None = None,
        max_neighbors: int | None = None,
        train_families: Sequence[str] = (),
        held_out_families: Sequence[str] = (),
        virtual_probability: float = 0.5,
        extra_edge_probability: float = 0.25,
    ):
        if kind not in {"real", "seeded_virtual", "episode_hybrid"}:
            raise ValueError("unknown topology regime kind")
        if int(selection_seed) < 0:
            raise ValueError("selection_seed must be non-negative")
        if not 0.0 <= float(virtual_probability) <= 1.0:
            raise ValueError("virtual_probability must be in [0, 1]")
        if not 0.0 <= float(extra_edge_probability) <= 1.0:
            raise ValueError("extra_edge_probability must be in [0, 1]")

        train = _families(train_families, field_name="train family")
        held_out = _families(held_out_families, field_name="held-out family")
        overlap = set(train).intersection(held_out)
        if overlap:
            raise ValueError(
                f"held-out graph families leak into training: {sorted(overlap)}"
            )
        if kind in {"seeded_virtual", "episode_hybrid"}:
            if num_nodes is None or int(num_nodes) <= 0:
                raise ValueError("virtual regimes require num_nodes > 0")
            if max_neighbors is None or int(max_neighbors) <= 0:
                raise ValueError("virtual regimes require max_neighbors > 0")
            if not train:
                raise ValueError("virtual regimes require at least one train family")
            unknown = set((*train, *held_out)).difference(VIRTUAL_FAMILIES)
            if unknown:
                raise ValueError(f"unknown virtual graph families: {sorted(unknown)}")
            for family in (*train, *held_out):
                named_topology(
                    int(num_nodes),
                    family,
                    max_neighbors=int(max_neighbors),
                    seed=int(selection_seed),
                    extra_edge_prob=float(extra_edge_probability),
                )
        if kind in {"real", "episode_hybrid"} and real is None:
            raise ValueError(f"{kind} regime requires a real topology")
        if (
            kind == "episode_hybrid"
            and real is not None
            and real.topology.num_nodes != int(num_nodes)
        ):
            raise ValueError("hybrid real and virtual graphs must have the same node count")

        self.kind = kind
        self.selection_seed = int(selection_seed)
        self.real_topology = real
        self.num_nodes = None if num_nodes is None else int(num_nodes)
        self.max_neighbors = None if max_neighbors is None else int(max_neighbors)
        self.train_families = train
        self.held_out_families = held_out
        self.virtual_probability = float(virtual_probability)
        self.extra_edge_probability = float(extra_edge_probability)

    @classmethod
    def real(
        cls,
        topology: RealTopology,
        *,
        selection_seed: int = 0,
        held_out_families: Sequence[str] = (),
    ) -> "TopologyRegime":
        return cls(
            kind="real",
            selection_seed=selection_seed,
            real=topology,
            held_out_families=held_out_families,
        )

    @classmethod
    def seeded_virtual(
        cls,
        *,
        num_nodes: int,
        max_neighbors: int,
        train_families: Sequence[str],
        held_out_families: Sequence[str] = (),
        selection_seed: int = 0,
        extra_edge_probability: float = 0.25,
    ) -> "TopologyRegime":
        return cls(
            kind="seeded_virtual",
            selection_seed=selection_seed,
            num_nodes=num_nodes,
            max_neighbors=max_neighbors,
            train_families=train_families,
            held_out_families=held_out_families,
            extra_edge_probability=extra_edge_probability,
        )

    @classmethod
    def episode_hybrid(
        cls,
        real: RealTopology,
        *,
        num_nodes: int,
        max_neighbors: int,
        train_families: Sequence[str],
        held_out_families: Sequence[str] = (),
        selection_seed: int = 0,
        virtual_probability: float = 0.5,
        extra_edge_probability: float = 0.25,
    ) -> "TopologyRegime":
        if real.topology.num_nodes != int(num_nodes):
            raise ValueError("hybrid real and virtual graphs must have the same node count")
        return cls(
            kind="episode_hybrid",
            selection_seed=selection_seed,
            real=real,
            num_nodes=num_nodes,
            max_neighbors=max_neighbors,
            train_families=train_families,
            held_out_families=held_out_families,
            virtual_probability=virtual_probability,
            extra_edge_probability=extra_edge_probability,
        )

    def _rng(self, episode: int, split: str) -> np.random.Generator:
        if int(episode) < 0:
            raise ValueError("episode must be non-negative")
        if split not in _SPLIT_CODES:
            raise ValueError("split must be train, val, or test")
        sequence = np.random.SeedSequence(
            [self.selection_seed, _SPLIT_CODES[split], int(episode)]
        )
        return np.random.default_rng(sequence)

    def _guard_family(self, family: str, split: str) -> None:
        if split in {"train", "val"} and family in self.held_out_families:
            raise ValueError(
                f"held-out graph family {family!r} cannot be used for {split}"
            )

    def _virtual_family(
        self,
        rng: np.random.Generator,
        split: str,
        requested: str | None,
    ) -> str:
        if requested is not None:
            family = _family_name(requested, field_name="virtual family")
            declared = set((*self.train_families, *self.held_out_families))
            if family not in declared:
                raise ValueError(f"undeclared virtual graph family: {family!r}")
            self._guard_family(family, split)
            return family
        candidates = (
            self.held_out_families
            if split == "test" and self.held_out_families
            else self.train_families
        )
        return candidates[int(rng.integers(0, len(candidates)))]

    def sample(
        self,
        episode: int,
        *,
        split: str = "train",
        virtual_family: str | None = None,
    ) -> EpisodeTopology:
        """Resolve one deterministic whole-episode graph."""

        rng = self._rng(episode, split)
        if virtual_family is not None:
            family = _family_name(virtual_family, field_name="virtual family")
            declared = set((*self.train_families, *self.held_out_families))
            if family not in declared:
                raise ValueError(f"undeclared virtual graph family: {family!r}")
            self._guard_family(family, split)
        use_virtual = self.kind == "seeded_virtual"
        if self.kind == "episode_hybrid":
            use_virtual = bool(rng.random() < self.virtual_probability)

        graph_seed: int | None = None
        if use_virtual:
            family = self._virtual_family(rng, split, virtual_family)
            graph_seed = int(rng.integers(0, 2**32, dtype=np.uint32))
            assert self.num_nodes is not None and self.max_neighbors is not None
            topology = named_topology(
                self.num_nodes,
                family,
                max_neighbors=self.max_neighbors,
                seed=graph_seed,
                extra_edge_prob=self.extra_edge_probability,
            )
            if not is_connected(topology):
                raise RuntimeError("virtual topology generator violated connected-graph contract")
            origin = "seeded_virtual"
            source: dict[str, Any] = {
                "generator": "autorole.graph.topology.named_topology",
                "num_nodes": self.num_nodes,
                "max_neighbors": self.max_neighbors,
                "extra_edge_probability": self.extra_edge_probability,
            }
        else:
            if virtual_family is not None and self.kind == "real":
                raise ValueError("a real-only regime cannot select a virtual family")
            assert self.real_topology is not None
            family = self.real_topology.family
            self._guard_family(family, split)
            topology = self.real_topology.topology
            origin = str(
                self.real_topology.provenance.get(
                    "topology_evidence_class", "dataset_nonvirtual"
                )
            )
            source = deepcopy(dict(self.real_topology.provenance))

        graph_hash = topology_sha256(topology)
        provenance: dict[str, Any] = {
            "schema": REGIME_SCHEMA,
            "selection_seed": self.selection_seed,
            "episode": int(episode),
            "split": split,
            "origin": origin,
            "family": family,
            "graph_seed": graph_seed,
            "direction_contract": EDGE_INDEX_DIRECTION,
            "source": source,
        }
        if self.kind == "episode_hybrid":
            provenance["composition"] = "whole_episode_single_origin_no_edge_mixing"
            provenance["virtual_probability"] = self.virtual_probability
        provenance["graph_hash"] = graph_hash
        return EpisodeTopology(
            topology=topology,
            regime=self.kind,
            origin=origin,
            family=family,
            seed=graph_seed,
            episode=int(episode),
            split=split,
            graph_hash=graph_hash,
            provenance=provenance,
        )


__all__ = [
    "EDGE_INDEX_DIRECTION",
    "EpisodeTopology",
    "REGIME_SCHEMA",
    "RealTopology",
    "TopologyRegime",
    "VIRTUAL_FAMILIES",
    "topology_sha256",
]

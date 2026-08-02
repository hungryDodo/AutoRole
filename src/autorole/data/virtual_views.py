"""Leakage-safe causal virtual views for single-node time-series datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import deque

import numpy as np

from autorole.data.types import SensorGraphData, SplitInfo
from autorole.graph.topology import Topology, edge_index_to_topology, named_topology


@dataclass(frozen=True)
class CausalVirtualViewConfig:
    num_nodes: int = 8
    max_lag: int = 8
    noise_std: float = 0.02
    gain_min: float = 0.8
    gain_max: float = 1.2
    lag_strategy: str = "independent"
    lag_per_hop: int = 1
    attenuation_per_hop: float = 0.9
    topology_kind: str = "random_connected"
    max_neighbors: int = 4
    coordinate_area_m: tuple[float, float] = (4.0, 4.0)
    seed: int = 23

    def validate(self) -> None:
        if self.num_nodes <= 1 or self.max_lag < 0:
            raise ValueError("virtual views require at least two nodes and a non-negative lag")
        if self.noise_std < 0 or self.gain_min <= 0 or self.gain_max < self.gain_min:
            raise ValueError("virtual view noise/gain bounds are invalid")
        if self.lag_strategy not in {"independent", "graph_distance"}:
            raise ValueError("lag_strategy must be independent or graph_distance")
        if self.lag_per_hop <= 0 or not 0.0 < self.attenuation_per_hop <= 1.0:
            raise ValueError("graph propagation lag/attenuation is invalid")
        if self.max_neighbors <= 0:
            raise ValueError("max_neighbors must be positive")
        if len(self.coordinate_area_m) != 2 or min(self.coordinate_area_m) <= 0:
            raise ValueError("coordinate area must contain two positive dimensions")


def _split_assignment(split: SplitInfo, length: int, groups: np.ndarray) -> np.ndarray:
    assignment = np.full(length, -1, dtype=np.int8)
    group_owner: dict[str, int] = {}
    for split_id, name in enumerate(("train", "val", "test")):
        indices = np.asarray(getattr(split, name), dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= length):
            raise ValueError(f"{name} split indices are malformed")
        if np.any(assignment[indices] >= 0):
            raise ValueError("train/val/test indices overlap")
        assignment[indices] = split_id
        for group in np.unique(groups[indices]):
            key = str(group)
            previous = group_owner.setdefault(key, split_id)
            if previous != split_id:
                raise ValueError(f"group {key!r} appears in multiple splits")
    return assignment


def causal_time_groups(data: SensorGraphData) -> np.ndarray:
    for key in ("groups_by_time", "run_ids", "time_groups"):
        if key in data.metadata:
            values = np.asarray(data.metadata[key], dtype=object)
            if values.ndim != 1 or len(values) != data.x.shape[0]:
                raise ValueError(f"metadata {key!r} must have one group per time step")
            return values.astype(str)
    declared = data.metadata.get("sequence_reset_indices")
    if declared is None:
        raise ValueError(
            "virtual views require groups_by_time or sequence_reset_indices provenance"
        )
    resets = np.asarray(declared)
    if resets.ndim != 1 or (
        resets.size and not np.issubdtype(resets.dtype, np.integer)
    ):
        raise ValueError("sequence_reset_indices must be an integer vector")
    resets = resets.astype(np.int64)
    if (
        resets.size == 0
        or 0 not in resets
        or np.any(resets < 0)
        or np.any(resets >= data.x.shape[0])
        or np.unique(resets).size != resets.size
    ):
        raise ValueError("sequence_reset_indices are malformed")
    starts = np.zeros(data.x.shape[0], dtype=np.int64)
    starts[resets] = 1
    return np.char.add("reset_segment_", (np.cumsum(starts) - 1).astype(str))


def _view_topology(config: CausalVirtualViewConfig) -> Topology:
    return named_topology(
        config.num_nodes,
        config.topology_kind,
        max_neighbors=min(config.max_neighbors, config.num_nodes - 1),
        seed=config.seed,
    )


def _topology_edges(topology: Topology) -> tuple[np.ndarray, np.ndarray]:
    edges = [
        (int(source), destination)
        for destination, row in enumerate(topology.neighbors)
        for source in row
        if int(source) >= 0
    ]
    edge_index = np.asarray(edges, dtype=np.int64).T
    return edge_index, np.ones(edge_index.shape[1], dtype=np.float32)


def _graph_hop_distances(topology: Topology, root: int = 0) -> np.ndarray:
    node_count = int(topology.neighbors.shape[0])
    outgoing = [[] for _ in range(node_count)]
    for destination, row in enumerate(topology.neighbors):
        for source in row:
            if int(source) >= 0:
                outgoing[int(source)].append(destination)
    hops = np.full(node_count, -1, dtype=np.int64)
    hops[root] = 0
    queue = deque([root])
    while queue:
        source = queue.popleft()
        for destination in outgoing[source]:
            if hops[destination] < 0:
                hops[destination] = hops[source] + 1
                queue.append(destination)
    if np.any(hops < 0):
        raise ValueError("virtual topology is not reachable from propagation root")
    return hops


def causal_view_parameters(
    config: CausalVirtualViewConfig,
    topology: Topology,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve lags/gains and graph hops under the declared view strategy."""

    hops = _graph_hop_distances(topology)
    if config.lag_strategy == "graph_distance":
        lags = hops * int(config.lag_per_hop)
    else:
        lags = np.zeros(config.num_nodes, dtype=np.int64)
        if config.max_lag:
            lags[1:] = rng.integers(1, config.max_lag + 1, config.num_nodes - 1)
    gains = rng.uniform(config.gain_min, config.gain_max, config.num_nodes)
    if config.lag_strategy == "graph_distance":
        gains *= np.power(config.attenuation_per_hop, hops)
    gains[0] = 1.0
    return lags.astype(np.int64), gains, hops


def causal_view_topology(
    config: CausalVirtualViewConfig, topology: Topology, hops: np.ndarray
) -> Topology:
    """Orient graph-propagation views from lower to higher hop distance."""

    if config.lag_strategy != "graph_distance":
        return topology
    edges = {
        (int(source), destination)
        for destination, row in enumerate(topology.neighbors)
        for source in row
        if int(source) >= 0 and hops[int(source)] < hops[destination]
    }
    if not edges:
        raise ValueError("graph propagation topology has no causal edges")
    edge_index = np.asarray(sorted(edges), dtype=np.int64).T
    oriented = edge_index_to_topology(
        edge_index,
        config.num_nodes,
        max_neighbors=min(config.max_neighbors, config.num_nodes - 1),
    )
    indegree = np.count_nonzero(oriented.neighbors >= 0, axis=1)
    if indegree[0] != 0 or np.any(indegree[1:] == 0):
        raise ValueError("graph propagation topology is not rooted at node zero")
    return oriented


def causal_view_provenance(
    config: CausalVirtualViewConfig, hops: np.ndarray
) -> dict[str, object]:
    """Describe whether the virtual graph also defines signal propagation."""

    if config.lag_strategy == "graph_distance":
        return {
            "node_construction": (
                "causal_graph_distance_propagation_views_not_physical_sensors"
            ),
            "topology_claim": (
                "joint_synthetic_propagation_and_communication_graph_not_physical_geometry"
            ),
            "virtual_graph_hops": np.asarray(hops, dtype=np.int64).tolist(),
            "propagation_root_node": 0,
        }
    return {
        "node_construction": (
            "causal_lag_gain_noise_augmentation_views_not_physical_sensors"
        ),
        "topology_claim": (
            "communication_domain_randomization_not_physical_geometry_or_convergence"
        ),
    }


def _virtual_labels(data: SensorGraphData, source_node: int, nodes: int) -> dict[str, np.ndarray]:
    output = {}
    for name, raw in data.labels.items():
        values = np.asarray(raw)
        if values.ndim == 1 and values.shape[0] == data.x.shape[0]:
            selected = values
        elif values.ndim >= 2 and values.shape[:2] == data.x.shape[:2]:
            selected = values[:, source_node]
            if selected.ndim == 2 and selected.shape[-1] == 1:
                selected = selected[:, 0]
        else:
            continue
        if selected.ndim == 1:
            output[name] = np.repeat(selected[:, None], nodes, axis=1)
    return output


def virtualize_sensor_node(
    data: SensorGraphData,
    source_node: int,
    config: CausalVirtualViewConfig,
    *,
    source_fingerprint: str | None = None,
) -> SensorGraphData:
    """Turn one real sensor stream into explicitly synthetic causal agent views.

    A view may read only an earlier sample in the same physical run and split. The
    resulting nodes are augmentation views, never evidence of physical sensors or
    of a real communication/propagation graph.
    """

    config.validate()
    if data.split is None:
        raise ValueError("virtual views require an explicit train/val/test split")
    if data.x.ndim != 3 or data.mask.shape != data.x.shape:
        raise ValueError("source data must have [time, nodes, channels] x/mask")
    if source_node < 0 or source_node >= data.x.shape[1]:
        raise ValueError("source node is out of range")
    groups = causal_time_groups(data)
    assignment = _split_assignment(data.split, data.x.shape[0], groups)
    rng = np.random.default_rng(config.seed)
    topology = _view_topology(config)
    lags, gains, hops = causal_view_parameters(config, topology, rng)
    topology = causal_view_topology(config, topology, hops)
    base = np.asarray(data.x[:, source_node], dtype=np.float32)
    base_mask = np.asarray(data.mask[:, source_node], dtype=np.float32)
    time_steps, channels = base.shape
    values = np.zeros((time_steps, config.num_nodes, channels), dtype=np.float32)
    mask = np.zeros_like(values)
    for node, lag in enumerate(lags):
        lag = int(lag)
        for target in range(lag, time_steps):
            source = target - lag
            safe = (
                assignment[target] >= 0
                and assignment[target] == assignment[source]
                and groups[target] == groups[source]
            )
            if not safe:
                continue
            valid = base_mask[source]
            noise = (
                np.zeros(channels, dtype=np.float32)
                if node == 0 or config.noise_std == 0
                else rng.normal(0.0, config.noise_std, size=channels).astype(np.float32)
            )
            values[target, node] = np.where(
                valid > 0, gains[node] * base[source] + noise, 0.0
            )
            mask[target, node] = valid

    width, height = config.coordinate_area_m
    coords = rng.uniform((0.0, 0.0), (width, height), size=(config.num_nodes, 2)).astype(
        np.float32
    )
    edge_index, edge_weight = _topology_edges(topology)
    reset_indices = {0, *map(int, data.metadata.get("sequence_reset_indices", [0]))}
    reset_indices.update(
        index for index in range(1, time_steps) if groups[index] != groups[index - 1]
    )
    explicit_groups = any(
        key in data.metadata for key in ("groups_by_time", "run_ids", "time_groups")
    )
    metadata = {
        "dataset": f"{data.metadata.get('dataset', 'timeseries')}_virtual_views",
        "source_dataset": data.metadata.get("dataset", "unknown"),
        "source_fingerprint": source_fingerprint,
        "source_node_index": int(source_node),
        "source_node_id": str(data.node_ids[source_node]),
        "virtual_view_config": asdict(config),
        "virtual_lags": lags.tolist(),
        "virtual_gains": gains.tolist(),
        **causal_view_provenance(config, hops),
        **({"groups_by_time": groups.tolist()} if explicit_groups else {}),
        "group_provenance": (
            "copied_explicit_source_groups"
            if explicit_groups
            else "derived_from_source_sequence_reset_indices"
        ),
        "sequence_reset_indices": sorted(reset_indices),
        "coordinate_provenance": f"seeded_virtual_uniform:seed={config.seed}",
        "graph_provenance": f"seeded_virtual:{config.topology_kind}:seed={config.seed}",
        "causality_contract": "source_time<=target_time_and_same_group_and_same_split",
        "label_contract": "global_current_target_repeated_across_delayed_views",
    }
    result = SensorGraphData(
        x=values,
        mask=mask,
        timestamps=np.asarray(data.timestamps).copy(),
        node_ids=[f"virtual_view_{index}" for index in range(config.num_nodes)],
        channel_names=list(data.channel_names),
        coords=coords,
        edge_index=edge_index,
        edge_weight=edge_weight,
        labels=_virtual_labels(data, source_node, config.num_nodes),
        metadata=metadata,
        split=SplitInfo(
            train=np.asarray(data.split.train, dtype=np.int64).copy(),
            val=np.asarray(data.split.val, dtype=np.int64).copy(),
            test=np.asarray(data.split.test, dtype=np.int64).copy(),
        ),
    )
    result.fit_normalization()
    return result


__all__ = [
    "CausalVirtualViewConfig",
    "causal_time_groups",
    "causal_view_parameters",
    "causal_view_provenance",
    "causal_view_topology",
    "virtualize_sensor_node",
]

"""Memory-bounded causal virtual views for long single-sensor time series.

Unlike :func:`autorole.data.virtual_views.virtualize_sensor_node`, this module never
constructs ``[all_time, virtual_nodes, channels]`` arrays.  It stores compact
reset-safe source intervals and materializes only the requested replay window.
Virtual nodes are augmentation views, not physical sensors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.types import SensorGraphData, SplitInfo
from autorole.data.virtual_views import (
    CausalVirtualViewConfig,
    causal_view_parameters,
    causal_view_provenance,
    causal_view_topology,
)
from autorole.graph.topology import Topology, named_topology
from autorole.sim.data_replay import (
    RUN_ID_KEYS,
    SAMPLING_POLICY,
    ReplaySensorGraphBatch,
    _reset_reasons,
    _split_indices,
)
from autorole.tasks.temporal_multitask import (
    TemporalMultiTaskBatch,
    build_temporal_multitask,
)


_MASK64 = (1 << 64) - 1


def _seed_sequence(seed: int, domain: int) -> np.random.SeedSequence:
    value = int(seed) & _MASK64
    return np.random.SeedSequence([value & 0xFFFFFFFF, value >> 32, int(domain)])


def _mix64(values: np.ndarray) -> np.ndarray:
    """Vectorized SplitMix64 finalizer used for order-independent noise keys."""

    mixed = np.asarray(values, dtype=np.uint64).copy()
    mixed ^= mixed >> np.uint64(30)
    mixed *= np.uint64(0xBF58476D1CE4E5B9)
    mixed ^= mixed >> np.uint64(27)
    mixed *= np.uint64(0x94D049BB133111EB)
    mixed ^= mixed >> np.uint64(31)
    return mixed


def _keyed_normal(
    targets: np.ndarray,
    node: int,
    channels: int,
    seed: int,
) -> np.ndarray:
    """Return Gaussian noise keyed by absolute target/node/channel coordinates."""

    times = np.asarray(targets, dtype=np.uint64)[:, None]
    channel_ids = np.arange(channels, dtype=np.uint64)[None, :]
    node_key = np.uint64(((int(node) + 1) * 0xD2B74407B1CE6E93) & _MASK64)
    seed_key = np.uint64(int(seed) & _MASK64)
    state = (
        times * np.uint64(0x9E3779B97F4A7C15)
        ^ channel_ids * np.uint64(0xCA5A826395121157)
        ^ node_key
        ^ seed_key
    )
    first = _mix64(state)
    second = _mix64(first ^ np.uint64(0xA24BAED4963EE407))
    unit = 1.0 / float(1 << 53)
    u1 = np.maximum(((first >> np.uint64(11)).astype(np.float64) + 0.5) * unit, 1e-15)
    u2 = ((second >> np.uint64(11)).astype(np.float64) + 0.5) * unit
    return (np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)).astype(np.float32)


@dataclass(frozen=True)
class CompactReplaySegment:
    """A contiguous source interval; storage is independent of interval length."""

    split: str
    start: int
    stop: int
    reset_reasons: tuple[str, ...]
    run_id: str | None

    @property
    def length(self) -> int:
        return self.stop - self.start


def _run_vector(data: SensorGraphData) -> Sequence[Any] | np.ndarray | None:
    for key in RUN_ID_KEYS:
        if key not in data.metadata:
            continue
        values = data.metadata[key]
        if isinstance(values, (str, bytes)) or len(values) != data.x.shape[0]:
            raise ValueError(f"metadata {key!r} must have one value per time step")
        return values
    return None


def _compact_segments(
    data: SensorGraphData,
    *,
    split: str,
    gap_factor: float,
) -> tuple[CompactReplaySegment, ...]:
    indices = _split_indices(data, split)
    reasons = _reset_reasons(data, gap_factor=gap_factor)
    starts = {0}
    discontinuities = np.flatnonzero(np.diff(indices) != 1) + 1
    starts.update(int(value) for value in discontinuities)
    if reasons:
        declared = np.fromiter(sorted(reasons), dtype=np.int64)
        offsets = np.searchsorted(indices, declared)
        bounded_offsets = np.minimum(offsets, len(indices) - 1)
        inside = (offsets < len(indices)) & (indices[bounded_offsets] == declared)
        starts.update(int(value) for value in offsets[inside])
    ordered = sorted(starts)
    runs = _run_vector(data)
    discontinuity_set = set(int(value) for value in discontinuities)
    segments = []
    for number, offset in enumerate(ordered):
        next_offset = ordered[number + 1] if number + 1 < len(ordered) else len(indices)
        start = int(indices[offset])
        stop = int(indices[next_offset - 1]) + 1
        boundary = set(reasons.get(start, set()))
        if offset == 0:
            boundary.add("split_start")
        if offset in discontinuity_set:
            boundary.add("split_discontinuity")
        run_id = None if runs is None else str(runs[start])
        segments.append(
            CompactReplaySegment(split, start, stop, tuple(sorted(boundary)), run_id)
        )
    return tuple(segments)


def _source_labels(data: SensorGraphData, label_name: str, source_node: int) -> np.ndarray:
    if label_name not in data.labels:
        raise ValueError(f"online virtual replay requires label {label_name!r}")
    labels = np.asarray(data.labels[label_name])
    if labels.ndim == 3 and labels.shape[-1] == 1:
        labels = labels[..., 0]
    if labels.ndim == 1 and labels.shape[0] == data.x.shape[0]:
        selected = labels
    elif labels.ndim == 2 and labels.shape == data.x.shape[:2]:
        selected = labels[:, source_node]
    else:
        raise ValueError(f"label {label_name!r} must have shape [time] or [time, nodes]")
    if not np.isfinite(selected).all() or not np.isin(selected, (0, 1)).all():
        raise ValueError(f"label {label_name!r} must contain finite binary 0/1 targets")
    return selected.astype(np.float32, copy=False)


class CausalVirtualWindowGenerator:
    """Generate deterministic virtual views for one reset-safe source window."""

    def __init__(
        self,
        data: SensorGraphData,
        source_node: int,
        config: CausalVirtualViewConfig,
    ) -> None:
        config.validate()
        if data.x.ndim != 3 or data.mask.shape != data.x.shape:
            raise ValueError("source x/mask must share shape [time, nodes, channels]")
        if source_node < 0 or source_node >= data.x.shape[1]:
            raise ValueError("source node is out of range")
        self.data = data
        self.source_node = int(source_node)
        self.config = config
        rng = np.random.default_rng(_seed_sequence(config.seed, 0xA11CE))
        self.topology = named_topology(
            config.num_nodes,
            config.topology_kind,
            max_neighbors=min(config.max_neighbors, config.num_nodes - 1),
            seed=config.seed,
        )
        self.lags, gains, self.graph_hops = causal_view_parameters(
            config, self.topology, rng
        )
        self.topology = causal_view_topology(
            config, self.topology, self.graph_hops
        )
        self.gains = gains.astype(np.float32)
        coordinate_rng = np.random.default_rng(_seed_sequence(config.seed, 0xC00D))
        self.positions = coordinate_rng.uniform(
            (0.0, 0.0), config.coordinate_area_m, size=(config.num_nodes, 2)
        ).astype(np.float32)

    def generate(
        self,
        source_indices: np.ndarray,
        *,
        segment_start: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Materialize only ``source_indices``, masking lags before ``segment_start``."""

        indices = np.asarray(source_indices)
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or not len(indices):
            raise ValueError("source_indices must be a non-empty integer vector")
        indices = indices.astype(np.int64, copy=False)
        if np.any(indices < 0) or np.any(indices >= self.data.x.shape[0]):
            raise ValueError("source_indices contain an out-of-range index")
        if len(indices) > 1 and np.any(np.diff(indices) != 1):
            raise ValueError("an online virtual window must be contiguous")
        if segment_start < 0 or segment_start > int(indices[0]):
            raise ValueError("segment_start must be a valid causal boundary")
        channels = int(self.data.x.shape[2])
        values = np.zeros((len(indices), self.config.num_nodes, channels), dtype=np.float32)
        mask = np.zeros_like(values)
        for node, lag_value in enumerate(self.lags):
            lag = int(lag_value)
            delayed = indices - lag
            safe = delayed >= int(segment_start)
            if not np.any(safe):
                continue
            selected = delayed[safe]
            observed = np.asarray(
                self.data.mask[selected, self.source_node], dtype=np.float32
            )
            source = np.asarray(self.data.x[selected, self.source_node], dtype=np.float32)
            noise = np.zeros_like(source)
            if node and self.config.noise_std:
                noise = _keyed_normal(indices[safe], node, channels, self.config.seed)
                noise *= np.float32(self.config.noise_std)
            transformed = self.gains[node] * source + noise
            values[safe, node] = np.where(observed > 0, transformed, 0.0)
            mask[safe, node] = observed
        return values, mask

    @property
    def topology_provenance(self) -> str:
        return f"seeded_virtual:{self.config.topology_kind}:seed={self.config.seed}"


class OnlineCausalVirtualReplayFactory:
    """Replay-compatible sampler with O(window) virtual tensor allocation."""

    def __init__(
        self,
        data: SensorGraphData,
        config: CausalVirtualViewConfig,
        *,
        source_node: int = 0,
        split: str = "train",
        label_name: str = "event",
        episode_steps: int | None = None,
        selection_seed: int = 0,
        gap_factor: float = 1.5,
        source_fingerprint: str | None = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("online virtual replay requires an isolated train, val, or test split")
        if data.split is None:
            raise ValueError("online virtual replay requires an explicit split")
        if episode_steps is not None and episode_steps <= 0:
            raise ValueError("episode_steps must be positive")
        self.data = data
        self.config = config
        self.source_node = int(source_node)
        self.split = split
        self.label_name = label_name
        self.episode_steps = episode_steps
        self.selection_seed = int(selection_seed)
        self.source_fingerprint = source_fingerprint
        self.generator = CausalVirtualWindowGenerator(data, source_node, config)
        self.labels = _source_labels(data, label_name, source_node)
        self.segments = _compact_segments(data, split=split, gap_factor=gap_factor)
        boundary_sources = [f"SensorGraphData.split.{split}"]
        if "sequence_reset_indices" in data.metadata:
            boundary_sources.append("metadata.sequence_reset_indices")
        boundary_sources.extend(
            f"metadata.{key}" for key in RUN_ID_KEYS if key in data.metadata
        )
        if "expected_period_seconds" in data.metadata:
            boundary_sources.append("metadata.expected_period_seconds_timestamp_gaps")
        self.boundary_provenance = tuple(boundary_sources)
        if not self.segments:
            raise ValueError(f"split {split!r} has no replayable segments")

    @property
    def topology(self) -> Topology:
        return self.generator.topology

    @property
    def topology_provenance(self) -> str:
        return self.generator.topology_provenance

    def _window(self, seed: int, requested: int) -> tuple[CompactReplaySegment, np.ndarray, int]:
        rng = np.random.default_rng(
            _seed_sequence(self.selection_seed ^ int(seed), 0x5E1EC7)
        )
        segment = self.segments[int(rng.integers(0, len(self.segments)))]
        length = min(requested, segment.length)
        max_offset = segment.length - length
        offset = int(rng.integers(0, max_offset + 1)) if max_offset else 0
        start = segment.start + offset
        return segment, np.arange(start, start + length, dtype=np.int64), offset

    def __call__(self, cfg: Mapping[str, Any], seed: int) -> ReplaySensorGraphBatch:
        nodes = int(cfg["data"]["num_nodes"])
        channels = int(cfg["model"]["sensor_dim"])
        if nodes != self.config.num_nodes:
            raise ValueError(
                f"config has {nodes} nodes but virtual replay has {self.config.num_nodes}"
            )
        if channels != self.data.x.shape[2]:
            raise ValueError(
                f"config sensor_dim is {channels} but source data has "
                f"{self.data.x.shape[2]} channels"
            )
        actual_degree = int(np.max(np.sum(self.topology.neighbors >= 0, axis=1)))
        if int(cfg["graph"]["max_neighbors"]) < actual_degree:
            raise ValueError(
                "config graph.max_neighbors is smaller than the virtual topology degree"
            )
        requested = int(
            self.episode_steps
            if self.episode_steps is not None
            else cfg["data"].get("num_steps", 1)
        )
        if requested <= 0:
            raise ValueError("config data.num_steps must be positive")
        segment, indices, offset = self._window(seed, requested)
        values, mask = self.generator.generate(indices, segment_start=segment.start)
        event = np.repeat(self.labels[indices, None], self.config.num_nodes, axis=1)
        reset_reasons = list(segment.reset_reasons) if offset == 0 else ["episode_window_start"]
        x_mask_bytes = values.nbytes + mask.nbytes
        batch_bytes = x_mask_bytes + event.nbytes
        view_provenance = causal_view_provenance(
            self.config, self.generator.graph_hops
        )
        info = {
            "replay_kind": "online_causal_virtual_views",
            "sampling_policy": SAMPLING_POLICY,
            "split": self.split,
            "source_start": int(indices[0]),
            "source_stop": int(indices[-1]) + 1,
            "source_length": int(len(indices)),
            "source_segment_start": segment.start,
            "source_segment_stop": segment.stop,
            "run_id": segment.run_id,
            "reset_reasons": reset_reasons,
            "label_name": self.label_name,
            "label_provenance": self.data.metadata.get(
                "label_provenance", f"SensorGraphData.labels.{self.label_name}"
            ),
            "label_contract": "global_current_target_repeated_across_delayed_views",
            "source_node_index": self.source_node,
            "source_node_id": str(self.data.node_ids[self.source_node]),
            "source_fingerprint": self.source_fingerprint,
            "virtual_lags": self.generator.lags.tolist(),
            "virtual_gains": self.generator.gains.tolist(),
            "virtual_view_config": asdict(self.config),
            **view_provenance,
            "topology_provenance": self.topology_provenance,
            "causality_contract": "lag_source_within_same_reset_safe_split_segment",
            "boundary_provenance": list(self.boundary_provenance),
            "noise_contract": "keyed_by_seed_absolute_target_node_channel",
            "online_window_x_mask_bytes": int(x_mask_bytes),
            "online_batch_tensor_bytes": int(batch_bytes),
        }
        return ReplaySensorGraphBatch(
            x=values,
            mask=mask,
            positions=self.generator.positions.copy(),
            event_region=event,
            event_center=np.full((len(indices), 2), np.nan, dtype=np.float32),
            source_indices=indices,
            coordinate_provenance=(
                f"seeded_virtual_uniform:seed={self.config.seed}:not_physical_coordinates"
            ),
            replay_info=info,
        )

    def describe(self) -> dict[str, Any]:
        lengths = np.asarray([segment.length for segment in self.segments], dtype=np.int64)
        time_steps, _, channels = self.data.x.shape
        dense_bytes = int(time_steps * self.config.num_nodes * channels * 4 * 2)
        split_dense_bytes = int(lengths.sum() * self.config.num_nodes * channels * 4 * 2)
        parameter_bytes = int(
            self.generator.lags.nbytes
            + self.generator.gains.nbytes
            + self.generator.positions.nbytes
            + self.topology.neighbors.nbytes
            + self.topology.distances.nbytes
        )
        return {
            "dataset": self.data.metadata.get("dataset", "unknown"),
            "split": self.split,
            "sampling_policy": SAMPLING_POLICY,
            "segments": len(self.segments),
            "segment_length_min": int(lengths.min()),
            "segment_length_max": int(lengths.max()),
            "segment_length_total": int(lengths.sum()),
            "source_nodes": int(self.data.x.shape[1]),
            "virtual_nodes": self.config.num_nodes,
            "channels": int(channels),
            "full_dense_virtual_x_mask_bytes": dense_bytes,
            "split_dense_virtual_x_mask_bytes": split_dense_bytes,
            "online_parameter_array_bytes": parameter_bytes,
            "materialization": "requested_window_only",
            **causal_view_provenance(self.config, self.generator.graph_hops),
            "boundary_provenance": list(self.boundary_provenance),
            "topology_provenance": self.topology_provenance,
        }


def sensor_graph_from_online_window(
    factory: OnlineCausalVirtualReplayFactory,
    batch: ReplaySensorGraphBatch,
) -> SensorGraphData:
    """Create a bounded graph artifact for training on one sampled window."""
    length = int(batch.x.shape[0])
    pairs = [
        (int(source), destination)
        for destination, row in enumerate(factory.topology.neighbors)
        for source in row
        if int(source) >= 0
    ]
    edge_index = np.asarray(pairs, dtype=np.int64).T
    return SensorGraphData(
        x=batch.x,
        mask=batch.mask,
        timestamps=np.asarray(factory.data.timestamps)[batch.source_indices],
        node_ids=[f"virtual_view_{node}" for node in range(factory.config.num_nodes)],
        channel_names=list(factory.data.channel_names),
        coords=batch.positions,
        edge_index=edge_index,
        labels={"event": batch.event_region},
        metadata={
            "dataset": f"{factory.data.metadata.get('dataset', 'timeseries')}_online_window",
            "sequence_reset_indices": [0],
            "graph_provenance": factory.topology_provenance,
            **{
                name: batch.replay_info[name]
                for name in (
                    "node_construction",
                    "topology_claim",
                    "virtual_view_config",
                    "virtual_lags",
                    "virtual_gains",
                    "virtual_graph_hops",
                    "propagation_root_node",
                )
                if name in batch.replay_info
            },
        },
        split=SplitInfo(
            train=np.arange(length, dtype=np.int64),
            val=np.empty(0, dtype=np.int64),
            test=np.empty(0, dtype=np.int64),
        ),
    )


def temporal_multitask_from_online_window(
    factory: OnlineCausalVirtualReplayFactory,
    batch: ReplaySensorGraphBatch,
    *,
    mask_ratio: float = 0.15,
    mask_mode: str = "temporal_block",
    block_length: int = 4,
    forecast_horizon: int = 1,
    seed: int = 0,
) -> TemporalMultiTaskBatch:
    """Build bounded multitask targets for one already sampled online window."""

    local = sensor_graph_from_online_window(factory, batch)
    task = build_temporal_multitask(
        local,
        split="train",
        topology=factory.topology,
        topology_provenance=factory.topology_provenance,
        mask_ratio=mask_ratio,
        mask_mode=mask_mode,
        block_length=block_length,
        forecast_horizon=forecast_horizon,
        seed=seed,
    )
    provenance = {
        **task.provenance,
        "source_split": factory.split,
        "source_indices": "original_source_time_indices",
        "generation": "online_window_no_full_dense_virtual_materialization",
        "node_claim": batch.replay_info["node_construction"],
        "causality_contract": batch.replay_info["causality_contract"],
    }
    return replace(task, source_indices=batch.source_indices.copy(), provenance=provenance)


def build_online_virtual_multitask(
    factory: OnlineCausalVirtualReplayFactory,
    cfg: Mapping[str, Any],
    replay_seed: int,
    **task_options: Any,
) -> TemporalMultiTaskBatch:
    """Sample one online replay window and construct bounded multitask targets."""

    batch = factory(cfg, replay_seed)
    return temporal_multitask_from_online_window(factory, batch, **task_options)


__all__ = [
    "CausalVirtualWindowGenerator",
    "CompactReplaySegment",
    "OnlineCausalVirtualReplayFactory",
    "build_online_virtual_multitask",
    "sensor_graph_from_online_window",
    "temporal_multitask_from_online_window",
]

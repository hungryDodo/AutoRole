"""Causal, reset-safe replay batches backed by :class:`SensorGraphData`.

The adapter deliberately keeps labels and source metadata out of actor observations.  A
``SensorGraphReplayFactory`` can be passed directly as ``AutoRoleParallelEnv.batch_factory``;
each call returns one window that cannot cross a split discontinuity, declared sequence reset,
timestamp gap, or known run boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.types import SensorGraphData, validated_split_info
from autorole.sim.replay_faults import SignalHoldoutSpec, apply_signal_holdout


RUN_ID_KEYS = (
    "run_ids",
    "run_id_by_time",
    "sequence_ids",
    "time_groups",
    "groups_by_time",
)

SAMPLING_POLICY = "uniform_segment_then_uniform_offset"
BINARY_BALANCED_SAMPLING_POLICY = (
    "binary_balanced_segment_then_uniform_offset"
)
SAMPLING_POLICIES = frozenset({SAMPLING_POLICY, BINARY_BALANCED_SAMPLING_POLICY})


@dataclass(frozen=True)
class ReplaySegment:
    """A maximal sequence that is safe to replay without recurrent-state reset."""

    split: str
    indices: tuple[int, ...]
    reset_reasons: tuple[str, ...]
    run_id: str | None


@dataclass
class ReplaySensorGraphBatch:
    """Protocol-compatible real-data batch plus audit-only replay metadata."""

    x: np.ndarray
    mask: np.ndarray
    positions: np.ndarray
    event_region: np.ndarray
    event_center: np.ndarray
    source_indices: np.ndarray
    coordinate_provenance: str
    replay_info: dict[str, Any]


def _validated_data(data: SensorGraphData, label_name: str) -> np.ndarray:
    x = np.asarray(data.x)
    mask = np.asarray(data.mask)
    if x.ndim != 3 or mask.shape != x.shape:
        raise ValueError("SensorGraphData x/mask must share shape [time, nodes, channels]")
    if len(data.timestamps) != x.shape[0]:
        raise ValueError("timestamps must have one entry per time step")
    if len(data.node_ids) != x.shape[1]:
        raise ValueError("node_ids must have one entry per node")
    if label_name not in data.labels:
        raise ValueError(f"real replay requires label {label_name!r}")
    labels = np.asarray(data.labels[label_name])
    if labels.ndim == 1 and labels.shape[0] == x.shape[0]:
        labels = np.repeat(labels[:, None], x.shape[1], axis=1)
    if labels.ndim == 3 and labels.shape[-1] == 1:
        labels = labels[..., 0]
    if labels.shape != x.shape[:2]:
        raise ValueError(
            f"label {label_name!r} must have shape [time, nodes] or [time], got {labels.shape}"
        )
    if not np.isfinite(labels).all():
        raise ValueError(f"label {label_name!r} contains non-finite values")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError(f"label {label_name!r} must contain only binary 0/1 targets")
    return labels.astype(np.float32, copy=False)


def _split_indices(data: SensorGraphData, split: str) -> np.ndarray:
    if split == "all":
        return np.arange(data.x.shape[0], dtype=np.int64)
    if data.split is None:
        raise ValueError("real replay requires an explicit SensorGraphData split")
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val, test, or all")
    checked = validated_split_info(data.split, int(data.x.shape[0]))
    indices = np.asarray(getattr(checked, split), dtype=np.int64)
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError(f"split {split!r} is empty or malformed")
    if np.any(indices < 0) or np.any(indices >= data.x.shape[0]):
        raise ValueError(f"split {split!r} contains out-of-range indices")
    if np.unique(indices).size != indices.size:
        raise ValueError(f"split {split!r} contains duplicate indices")
    return np.sort(indices)


def _metadata_vector(
    metadata: Mapping[str, Any], keys: Sequence[str], expected_length: int
) -> tuple[np.ndarray | None, str | None]:
    for key in keys:
        if key not in metadata:
            continue
        values = np.asarray(metadata[key], dtype=object)
        if values.ndim != 1 or len(values) != expected_length:
            raise ValueError(f"metadata {key!r} must have one value per time step")
        return values.astype(str), key
    return None, None


def _timestamp_seconds(timestamps: np.ndarray) -> np.ndarray | None:
    values = np.asarray(timestamps)
    if np.issubdtype(values.dtype, np.datetime64):
        nanoseconds = values.astype("datetime64[ns]").astype(np.int64)
        if np.any(nanoseconds == np.iinfo(np.int64).min):
            return None
        return nanoseconds.astype(np.float64) / 1_000_000_000.0
    if np.issubdtype(values.dtype, np.number):
        result = values.astype(np.float64)
        return result if np.isfinite(result).all() else None
    try:
        numeric = values.astype(np.float64)
        if np.isfinite(numeric).all():
            return numeric
    except (TypeError, ValueError):
        pass
    parsed = []
    try:
        for value in values:
            text = str(value).replace("Z", "+00:00")
            instant = datetime.fromisoformat(text)
            if instant.tzinfo is None:
                instant = instant.replace(tzinfo=timezone.utc)
            parsed.append(instant.timestamp())
    except (TypeError, ValueError, OverflowError):
        return None
    return np.asarray(parsed, dtype=np.float64)


def _reset_reasons(
    data: SensorGraphData,
    *,
    gap_factor: float,
) -> dict[int, set[str]]:
    if gap_factor <= 1.0:
        raise ValueError("gap_factor must be greater than 1")
    total_steps = int(data.x.shape[0])
    reasons: dict[int, set[str]] = {0: {"dataset_start"}}
    declared = data.metadata.get("sequence_reset_indices", [0])
    if not isinstance(declared, (list, tuple, np.ndarray)):
        raise ValueError("sequence_reset_indices must be a sequence")
    for raw_index in declared:
        index = int(raw_index)
        if index < 0 or index >= total_steps:
            raise ValueError("sequence_reset_indices contains an out-of-range index")
        reasons.setdefault(index, set()).add("declared_reset")

    run_ids, _ = _metadata_vector(data.metadata, RUN_ID_KEYS, total_steps)
    if run_ids is not None:
        for index in range(1, total_steps):
            if run_ids[index] != run_ids[index - 1]:
                reasons.setdefault(index, set()).add("run_change")

    expected_period = data.metadata.get("expected_period_seconds")
    if expected_period is not None:
        expected_period = float(expected_period)
        if expected_period <= 0:
            raise ValueError("expected_period_seconds must be positive")
        seconds = _timestamp_seconds(np.asarray(data.timestamps))
        if seconds is not None and len(seconds) > 1:
            gaps = np.diff(seconds)
            for index in np.flatnonzero(gaps > expected_period * gap_factor) + 1:
                reasons.setdefault(int(index), set()).add("timestamp_gap")
    return reasons


def build_replay_segments(
    data: SensorGraphData,
    *,
    split: str = "train",
    gap_factor: float = 1.5,
) -> tuple[ReplaySegment, ...]:
    """Partition a split into maximal causal sequences.

    Run IDs are consumed from any key in ``RUN_ID_KEYS`` when present.  A split index jump is
    itself a hard reset, so sparse/grouped splits never bridge excluded data.
    """

    indices = _split_indices(data, split)
    reasons = _reset_reasons(data, gap_factor=gap_factor)
    run_ids, _ = _metadata_vector(data.metadata, RUN_ID_KEYS, data.x.shape[0])
    starts: list[tuple[int, tuple[str, ...]]] = []
    first_reasons = {"split_start", *reasons.get(int(indices[0]), set())}
    starts.append((0, tuple(sorted(first_reasons))))
    for offset in range(1, len(indices)):
        current = int(indices[offset])
        previous = int(indices[offset - 1])
        boundary = set(reasons.get(current, set()))
        if current != previous + 1:
            boundary.add("split_discontinuity")
        if boundary:
            starts.append((offset, tuple(sorted(boundary))))

    segments = []
    for start_number, (offset, boundary_reasons) in enumerate(starts):
        stop = starts[start_number + 1][0] if start_number + 1 < len(starts) else len(indices)
        segment_indices = tuple(int(index) for index in indices[offset:stop])
        run_id = None if run_ids is None else str(run_ids[segment_indices[0]])
        segments.append(ReplaySegment(split, segment_indices, boundary_reasons, run_id))
    return tuple(segments)


class SensorGraphReplayFactory:
    """Create deterministic, causal real-data episodes for ``AutoRoleParallelEnv``."""

    def __init__(
        self,
        data: SensorGraphData,
        *,
        split: str = "train",
        label_name: str = "event",
        episode_steps: int | None = None,
        selection_seed: int = 0,
        coordinate_seed: int = 0,
        virtual_area_m: tuple[float, float] = (4.0, 4.0),
        gap_factor: float = 1.5,
        sampling_policy: str = SAMPLING_POLICY,
        signal_holdout: SignalHoldoutSpec | None = None,
    ):
        self.data = data
        self.split = split
        self.label_name = label_name
        self.labels = _validated_data(data, label_name)
        if episode_steps is not None and episode_steps <= 0:
            raise ValueError("episode_steps must be positive")
        if len(virtual_area_m) != 2 or min(virtual_area_m) <= 0:
            raise ValueError("virtual_area_m must contain two positive dimensions")
        self.episode_steps = episode_steps
        self.selection_seed = int(selection_seed)
        self.coordinate_seed = int(coordinate_seed)
        self.virtual_area_m = (float(virtual_area_m[0]), float(virtual_area_m[1]))
        if sampling_policy not in SAMPLING_POLICIES:
            raise ValueError(
                f"sampling_policy must be one of {sorted(SAMPLING_POLICIES)}"
            )
        self.sampling_policy = sampling_policy
        self.signal_holdout = signal_holdout
        if self.signal_holdout is not None:
            self.signal_holdout.validate(
                channels=data.x.shape[2], nodes=data.x.shape[1]
            )
        self.segments = build_replay_segments(data, split=split, gap_factor=gap_factor)
        if not self.segments:
            raise ValueError(f"split {split!r} has no replayable segments")
        self._balanced_segments: dict[int, tuple[ReplaySegment, ...]] = {}
        if self.sampling_policy == BINARY_BALANCED_SAMPLING_POLICY:
            negative: list[ReplaySegment] = []
            positive: list[ReplaySegment] = []
            for segment in self.segments:
                values = self.labels[np.asarray(segment.indices, dtype=np.int64)]
                if np.all(values <= 0.5):
                    negative.append(segment)
                elif np.all(values > 0.5):
                    positive.append(segment)
            if not negative or not positive:
                raise ValueError(
                    "binary-balanced replay requires at least one all-normal and "
                    "one all-positive reset-safe segment"
                )
            self._balanced_segments = {0: tuple(negative), 1: tuple(positive)}

    def _positions(self) -> tuple[np.ndarray, str]:
        node_count = int(self.data.x.shape[1])
        if self.data.coords is not None:
            coords = np.asarray(self.data.coords, dtype=np.float32)
            if coords.ndim != 2 or coords.shape[0] != node_count or coords.shape[1] < 2:
                raise ValueError("coords must have shape [nodes, >=2]")
            positions = coords[:, :2].copy()
            if not np.isfinite(positions).all():
                raise ValueError("coords contain non-finite values")
            source = str(self.data.metadata.get("coordinate_provenance", "dataset_coordinates"))
            if source.lower() == "absent":
                source = "dataset_coordinates:provenance_unspecified"
            return positions, source
        rng = np.random.default_rng(self.coordinate_seed)
        positions = rng.uniform(
            np.zeros(2), np.asarray(self.virtual_area_m), size=(node_count, 2)
        ).astype(np.float32)
        width, height = self.virtual_area_m
        provenance = (
            f"seeded_virtual:random_uniform:seed={self.coordinate_seed}:"
            f"area_m={width:g}x{height:g}"
        )
        return positions, provenance

    def _window(
        self, seed: int, requested_steps: int
    ) -> tuple[ReplaySegment, np.ndarray, int]:
        rng = np.random.default_rng(np.random.SeedSequence([self.selection_seed, int(seed)]))
        segments = self.segments
        if self.sampling_policy == BINARY_BALANCED_SAMPLING_POLICY:
            segments = self._balanced_segments[int(seed) % 2]
        segment = segments[int(rng.integers(0, len(segments)))]
        length = min(requested_steps, len(segment.indices))
        max_offset = len(segment.indices) - length
        offset = int(rng.integers(0, max_offset + 1)) if max_offset else 0
        indices = np.asarray(segment.indices[offset : offset + length], dtype=np.int64)
        return segment, indices, offset

    def __call__(self, cfg: Mapping[str, Any], seed: int) -> ReplaySensorGraphBatch:
        nodes, channels = self.data.x.shape[1:]
        configured_nodes = int(cfg["data"]["num_nodes"])
        configured_channels = int(cfg["model"]["sensor_dim"])
        if configured_nodes != nodes:
            raise ValueError(f"config has {configured_nodes} nodes but replay data has {nodes}")
        if configured_channels != channels:
            raise ValueError(
                f"config sensor_dim is {configured_channels} but replay data has {channels} channels"
            )
        requested_steps = int(
            self.episode_steps
            if self.episode_steps is not None
            else cfg["data"].get("num_steps", 1)
        )
        if requested_steps <= 0:
            raise ValueError("config data.num_steps must be positive")
        segment, indices, offset = self._window(seed, requested_steps)
        positions, coordinate_provenance = self._positions()
        label_provenance = self.data.metadata.get(
            "label_provenance", f"SensorGraphData.labels.{self.label_name}"
        )
        reset_reasons = (
            list(segment.reset_reasons) if offset == 0 else ["episode_window_start"]
        )
        values = np.asarray(self.data.x[indices], dtype=np.float32).copy()
        observed = np.asarray(self.data.mask[indices], dtype=np.float32).copy()
        holdout_manifest = None
        if self.signal_holdout is not None:
            values, observed, holdout_manifest = apply_signal_holdout(
                values,
                observed,
                split=self.split,
                episode_seed=int(seed),
                spec=self.signal_holdout,
            )
        info = {
            "replay_kind": "real_sensor_graph_causal",
            "sampling_policy": self.sampling_policy,
            "split": self.split,
            "source_start": int(indices[0]),
            "source_stop": int(indices[-1]) + 1,
            "source_length": int(len(indices)),
            "source_segment_start": int(segment.indices[0]),
            "source_segment_stop": int(segment.indices[-1]) + 1,
            "run_id": segment.run_id,
            "reset_reasons": reset_reasons,
            "label_name": self.label_name,
            "label_provenance": label_provenance,
            "signal_holdout": holdout_manifest,
        }
        return ReplaySensorGraphBatch(
            x=values,
            mask=observed,
            positions=positions,
            event_region=self.labels[indices].copy(),
            event_center=np.full((len(indices), 2), np.nan, dtype=np.float32),
            source_indices=indices,
            coordinate_provenance=coordinate_provenance,
            replay_info=info,
        )

    def describe(self) -> dict[str, Any]:
        positions, coordinate_provenance = self._positions()
        del positions
        return {
            "dataset": self.data.metadata.get("dataset", "unknown"),
            "split": self.split,
            "sampling_policy": self.sampling_policy,
            "segments": len(self.segments),
            "segment_lengths": [len(segment.indices) for segment in self.segments],
            "nodes": int(self.data.x.shape[1]),
            "channels": int(self.data.x.shape[2]),
            "label_name": self.label_name,
            "coordinate_provenance": coordinate_provenance,
            "signal_holdout": (
                None if self.signal_holdout is None else self.signal_holdout.as_dict()
            ),
        }


__all__ = [
    "ReplaySegment",
    "ReplaySensorGraphBatch",
    "BINARY_BALANCED_SAMPLING_POLICY",
    "SAMPLING_POLICY",
    "SAMPLING_POLICIES",
    "SensorGraphReplayFactory",
    "build_replay_segments",
]

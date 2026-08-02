"""Leakage-safe masked, forecast, neighbor-aggregation and event pretraining targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from autorole.data.types import SensorGraphData
from autorole.graph.topology import Topology
from autorole.sim.data_replay import build_replay_segments


@dataclass(frozen=True)
class TemporalMultiTaskBatch:
    input: np.ndarray
    input_mask: np.ndarray
    reconstruction_target: np.ndarray
    reconstruction_mask: np.ndarray
    forecast_target: np.ndarray
    forecast_mask: np.ndarray
    aggregation_target: np.ndarray
    aggregation_mask: np.ndarray
    event_target: np.ndarray | None
    event_mask: np.ndarray | None
    source_indices: np.ndarray
    provenance: dict[str, Any]


def _masked_positions(
    valid: np.ndarray,
    *,
    ratio: float,
    mode: str,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if not 0.0 <= ratio < 1.0:
        raise ValueError("mask ratio must be in [0, 1)")
    if mode not in {"point", "temporal_block", "node_block"}:
        raise ValueError("mask mode must be point, temporal_block, or node_block")
    if block_length <= 0:
        raise ValueError("block length must be positive")
    target_count = int(round(np.count_nonzero(valid) * ratio))
    selected = np.zeros_like(valid, dtype=bool)
    if target_count == 0:
        return selected
    if mode == "node_block":
        time_steps, node_count, _ = valid.shape
        held_count = min(
            node_count - 1,
            max(1, int(round(node_count * ratio))),
        )
        for start in range(0, time_steps, block_length):
            stop = min(start + block_length, time_steps)
            eligible = np.flatnonzero(valid[start:stop].any(axis=(0, 2)))
            if not eligible.size:
                continue
            held = rng.choice(
                eligible, size=min(held_count, eligible.size), replace=False
            )
            selected[start:stop, held] = valid[start:stop, held]
        return selected
    if mode == "point":
        candidates = np.flatnonzero(valid)
        chosen = rng.choice(candidates, size=min(target_count, candidates.size), replace=False)
        selected.reshape(-1)[chosen] = True
        return selected

    time_steps, node_count, channel_count = valid.shape
    attempts = 0
    max_attempts = max(target_count * 8, 32)
    while np.count_nonzero(selected) < target_count and attempts < max_attempts:
        node = int(rng.integers(0, node_count))
        channel = int(rng.integers(0, channel_count))
        start = int(rng.integers(0, time_steps))
        stop = min(start + block_length, time_steps)
        selected[start:stop, node, channel] |= valid[start:stop, node, channel]
        attempts += 1
    excess = np.count_nonzero(selected) - target_count
    if excess > 0:
        chosen = rng.choice(np.flatnonzero(selected), size=excess, replace=False)
        selected.reshape(-1)[chosen] = False
    elif excess < 0:
        remaining = np.flatnonzero(valid & ~selected)
        chosen = rng.choice(remaining, size=min(-excess, remaining.size), replace=False)
        selected.reshape(-1)[chosen] = True
    return selected


def _forecast_arrays(
    data: SensorGraphData,
    segments,
    source_indices: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    if horizon <= 0:
        raise ValueError("forecast horizon must be positive")
    target = np.zeros_like(data.x[source_indices], dtype=np.float32)
    mask = np.zeros_like(data.mask[source_indices], dtype=np.float32)
    output_offset = {int(index): offset for offset, index in enumerate(source_indices)}
    for segment in segments:
        for offset in range(max(len(segment.indices) - horizon, 0)):
            source = int(segment.indices[offset])
            destination = int(segment.indices[offset + horizon])
            row = output_offset[source]
            target[row] = data.x[destination]
            mask[row] = data.mask[destination]
    return target, mask


def neighbor_aggregation_targets(
    values: np.ndarray,
    observed: np.ndarray,
    topology: Topology | None,
) -> tuple[np.ndarray, np.ndarray]:
    target = np.zeros_like(values, dtype=np.float32)
    mask = np.zeros_like(observed, dtype=np.float32)
    if topology is None:
        return target, mask
    if topology.num_nodes != values.shape[1]:
        raise ValueError("topology node count differs from data")
    for receiver in range(topology.num_nodes):
        neighbors = topology.neighbors[receiver]
        neighbors = neighbors[neighbors >= 0].astype(np.int64)
        if not neighbors.size:
            continue
        neighbor_values = values[:, neighbors]
        neighbor_mask = observed[:, neighbors] > 0
        count = neighbor_mask.sum(axis=1)
        summed = (neighbor_values * neighbor_mask).sum(axis=1)
        valid = count > 0
        target[:, receiver] = summed / np.maximum(count, 1)
        mask[:, receiver] = valid.astype(np.float32)
    return target, mask


def build_temporal_multitask(
    data: SensorGraphData,
    *,
    split: str = "train",
    topology: Topology | None = None,
    topology_provenance: str | None = None,
    mask_ratio: float = 0.15,
    mask_mode: str = "temporal_block",
    block_length: int = 4,
    forecast_horizon: int = 1,
    mask_channels: tuple[int, ...] | None = None,
    seed: int = 0,
) -> TemporalMultiTaskBatch:
    """Build targets without crossing split gaps, run boundaries or reset points."""

    if topology is not None and not topology_provenance:
        raise ValueError("topology targets require explicit topology provenance")
    segments = build_replay_segments(data, split=split)
    source_indices = np.asarray(
        [index for segment in segments for index in segment.indices], dtype=np.int64
    )
    values = np.asarray(data.x[source_indices], dtype=np.float32)
    observed = np.asarray(data.mask[source_indices], dtype=np.float32)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xA17E]))
    eligible = observed > 0
    selected_channels = tuple(range(values.shape[2]))
    if mask_channels is not None:
        requested_channels = tuple(int(channel) for channel in mask_channels)
        selected_channels = tuple(sorted(requested_channels))
        if (
            not selected_channels
            or len(set(selected_channels)) != len(selected_channels)
            or selected_channels[0] < 0
            or selected_channels[-1] >= values.shape[2]
        ):
            raise ValueError("mask channels must be unique in-range channel indices")
        eligible = eligible.copy()
        excluded = np.ones(values.shape[2], dtype=bool)
        excluded[list(selected_channels)] = False
        eligible[..., excluded] = False
    reconstruction_mask = _masked_positions(
        eligible,
        ratio=mask_ratio,
        mode=mask_mode,
        block_length=block_length,
        rng=rng,
    ).astype(np.float32)
    input_values = values.copy()
    input_mask = observed.copy()
    input_values[reconstruction_mask > 0] = 0.0
    input_mask[reconstruction_mask > 0] = 0.0
    forecast_target, forecast_mask = _forecast_arrays(
        data, segments, source_indices, forecast_horizon
    )
    aggregation_target, aggregation_mask = neighbor_aggregation_targets(
        values, observed, topology
    )
    event_target = None
    event_mask = None
    if "event" in data.labels:
        event_target = np.asarray(data.labels["event"])[source_indices].astype(np.int64)
        if event_target.ndim == 1:
            event_target = np.repeat(event_target[:, None], values.shape[1], axis=1)
        if event_target.ndim == 3 and event_target.shape[-1] == 1:
            event_target = event_target[..., 0]
        if event_target.shape != values.shape[:2]:
            raise ValueError("event labels must have shape [time, nodes] or [time]")
        event_mask = (observed.sum(axis=-1) > 0).astype(np.float32)
    return TemporalMultiTaskBatch(
        input=input_values,
        input_mask=input_mask,
        reconstruction_target=values,
        reconstruction_mask=reconstruction_mask,
        forecast_target=forecast_target,
        forecast_mask=forecast_mask,
        aggregation_target=aggregation_target,
        aggregation_mask=aggregation_mask,
        event_target=event_target,
        event_mask=event_mask,
        source_indices=source_indices,
        provenance={
            "split": split,
            "segments": len(segments),
            "seed": int(seed),
            "mask_ratio": float(mask_ratio),
            "mask_mode": mask_mode,
            "block_length": int(block_length),
            "forecast_horizon": int(forecast_horizon),
            "mask_channels": list(selected_channels),
            "topology": topology_provenance or "none",
            "topology_claim": str(
                data.metadata.get(
                    "topology_claim",
                    "communication_task_only_not_physical_geometry"
                    if topology_provenance and "virtual" in topology_provenance
                    else "dataset_or_unspecified",
                )
            ),
        },
    )


__all__ = [
    "TemporalMultiTaskBatch",
    "build_temporal_multitask",
    "neighbor_aggregation_targets",
]

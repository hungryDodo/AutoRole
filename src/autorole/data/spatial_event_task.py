"""Train-calibrated moving spatial events on native sensor coordinates."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.types import SensorGraphData, validated_split_info


@dataclass(frozen=True)
class PreparedSpatialSource:
    source_id: str
    channel: str
    node_ids: tuple[str, ...]
    source_node_indices: tuple[int, ...]
    coords_xy: np.ndarray
    native_background: np.ndarray
    resampled_background: np.ndarray
    availability: np.ndarray
    train_pair_availability_rate: np.ndarray
    train_innovation_pools: tuple[np.ndarray, ...]
    validation_steps: np.ndarray
    sigma_m: float
    calibration: dict[str, Any]
    native_change: dict[str, Any]
    train_raw_innovations: np.ndarray | None = None
    train_pair_available: np.ndarray | None = None
    train_innovation_steps: np.ndarray | None = None


@dataclass(frozen=True)
class SpatialEventPlan:
    signal: np.ndarray
    active: np.ndarray
    centers_xy: np.ndarray
    event_ids: np.ndarray
    quadrants: tuple[str, ...]
    sigma_m: float
    amplitude_sigma: float
    seed: int


def _robust_center_scale(values: np.ndarray, floor: float) -> tuple[float, float]:
    if values.size < 32 or not np.all(np.isfinite(values)):
        raise ValueError("spatial source has too few finite train observations")
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    return center, max(scale, floor)


def _source_seed(seed: int, source_id: str, node: int = -1) -> int:
    raw = f"spatial-event-v1:{seed}:{source_id}:{node}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")


def _pair_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1 or len(rows) < 2 or np.any(np.diff(rows) != 1):
        raise ValueError("spatial event pilot requires one contiguous split")
    return rows[1:], rows[:-1]


def _farthest_roster(coords: np.ndarray, count: int) -> tuple[int, ...]:
    if not 1 <= count <= len(coords):
        raise ValueError("invalid density roster size")
    centroid = np.mean(coords, axis=0)
    first = int(np.argmin(np.linalg.norm(coords - centroid, axis=1)))
    selected = [first]
    minimum = np.linalg.norm(coords - coords[first], axis=1)
    while len(selected) < count:
        minimum[np.asarray(selected)] = -1.0
        candidate = int(np.argmax(minimum))
        selected.append(candidate)
        minimum = np.minimum(minimum, np.linalg.norm(coords - coords[candidate], axis=1))
    return tuple(sorted(selected))


def density_rosters(coords: np.ndarray) -> dict[str, tuple[int, ...]]:
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2 or not np.all(np.isfinite(coords)):
        raise ValueError("native XY coordinates are required")
    return {
        "native_full": tuple(range(len(coords))),
        "geometry_farthest_half": _farthest_roster(coords, (len(coords) + 1) // 2),
    }


def _native_change_diagnostic(
    innovations: np.ndarray,
    available: np.ndarray,
    coords: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    events = available & (np.abs(innovations) >= threshold)
    positive = np.any(events, axis=1)
    overlap = int(np.count_nonzero(events[1:] & events[:-1]))
    union = int(np.count_nonzero(events[1:] | events[:-1]))
    pair_distances: list[float] = []
    for row in np.flatnonzero(np.sum(events, axis=1) >= 2):
        nodes = np.flatnonzero(events[row])
        local = coords[nodes]
        distance = np.linalg.norm(local[:, None, :] - local[None, :, :], axis=-1)
        pair_distances.extend(distance[np.triu_indices(len(nodes), 1)].tolist())
    all_distance = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    all_pairs = all_distance[np.triu_indices(len(coords), 1)]
    distance_ratio = (
        float(np.median(pair_distances) / np.median(all_pairs)) if pair_distances else None
    )
    return {
        "threshold_abs_standardized_innovation": float(threshold),
        "windows": int(len(events)),
        "positive_windows": int(np.count_nonzero(positive)),
        "event_cells": int(np.count_nonzero(events)),
        "temporal_jaccard": float(overlap / max(union, 1)),
        "same_window_pair_distance_over_all_pair_median": distance_ratio,
        "native_event_label_available": False,
        "admission_eligible": False,
    }


def prepare_spatial_source(
    data: SensorGraphData,
    source_id: str,
    channel: str,
    preprocessing: Mapping[str, Any],
    *,
    resample_seed: int,
    native_change_threshold: float,
) -> PreparedSpatialSource:
    if data.coords is None or channel not in data.channel_names:
        raise ValueError(f"{source_id} lacks the requested native coordinate/channel")
    coords = np.asarray(data.coords, dtype=np.float64)[:, :2]
    if (
        coords.shape != (data.x.shape[1], 2)
        or len(coords) < 5
        or len(np.unique(coords, axis=0)) != len(coords)
        or not np.all(np.isfinite(coords))
        or np.any(np.ptp(coords, axis=0) <= 0.0)
    ):
        raise ValueError(f"{source_id} native coordinate shape changed")
    split = validated_split_info(data.split, len(data.x))
    _pair_rows(split.train)
    _pair_rows(split.val)
    index = data.channel_names.index(channel)
    values = np.asarray(data.x[:, :, index], dtype=np.float64)
    observed = np.asarray(data.mask[:, :, index], dtype=bool)
    floor = float(preprocessing["minimum_scale"])
    minimum_pairs = int(preprocessing["minimum_train_clean_innovation_pairs_per_node"])
    outlier_z = float(preprocessing["train_fit_value_outlier_abs_z"])
    clip_z = float(preprocessing["evaluation_innovation_clip_abs_z"])
    if floor <= 0.0 or minimum_pairs < 32 or outlier_z <= 0.0 or clip_z <= 0.0:
        raise ValueError("spatial preprocessing bounds must be positive")

    # Materialize only train and validation rows.  The development pilot must be
    # numerically invariant to every value and mask in the reserved test split.
    train_values = values[split.train]
    train_observed = observed[split.train]
    validation_values = values[split.val]
    validation_observed = observed[split.val]
    observed_count = np.sum(train_observed, axis=0)
    candidates = np.flatnonzero(observed_count >= minimum_pairs + 1)
    node_center = np.full(values.shape[1], np.nan, dtype=np.float64)
    node_scale = np.full(values.shape[1], np.nan, dtype=np.float64)
    for node in candidates:
        node_center[node], node_scale[node] = _robust_center_scale(
            train_values[:, node][train_observed[:, node]], floor
        )
    train_standardized = (
        train_values[:, candidates] - node_center[candidates]
    ) / node_scale[candidates]
    train_clean = (
        train_observed[:, candidates]
        & np.isfinite(train_standardized)
        & (np.abs(train_standardized) <= outlier_z)
    )
    raw_train_delta = train_standardized[1:] - train_standardized[:-1]
    train_pair_available = train_clean[1:] & train_clean[:-1]
    candidate_pairs = np.sum(train_pair_available, axis=0)
    keep = candidate_pairs >= minimum_pairs
    eligible = candidates[keep]
    if len(eligible) < 5:
        raise ValueError(f"{source_id} has too few train-calibrated spatial nodes")
    pair_counts = np.zeros(values.shape[1], dtype=np.int64)
    pair_counts[candidates] = candidate_pairs
    eligible_set = set(eligible.tolist())
    excluded = [
        {
            "source_node_index": int(node),
            "node_id": str(data.node_ids[node]),
            "train_observed_values": int(observed_count[node]),
            "train_clean_innovation_pairs": int(pair_counts[node]),
        }
        for node in range(values.shape[1]) if node not in eligible_set
    ]
    eligible_candidate_indices = np.flatnonzero(keep)
    raw_train_delta = raw_train_delta[:, eligible_candidate_indices]
    train_pair_available = train_pair_available[:, eligible_candidate_indices]
    train_innovation_steps = split.train[1:].copy()
    train_pair_availability_rate = np.mean(train_pair_available, axis=0)
    node_center = node_center[eligible]
    node_scale = node_scale[eligible]
    coords = coords[eligible]
    validation_values = validation_values[:, eligible]
    validation_observed = validation_observed[:, eligible]
    innovation_center = np.empty(len(eligible), dtype=np.float64)
    innovation_scale = np.empty(len(eligible), dtype=np.float64)
    pools: list[np.ndarray] = []
    for node in range(len(eligible)):
        delta = raw_train_delta[:, node][train_pair_available[:, node]]
        innovation_center[node], innovation_scale[node] = _robust_center_scale(delta, floor)
        normalized = (delta - innovation_center[node]) / innovation_scale[node]
        normalized = np.clip(normalized, -clip_z, clip_z)
        pools.append(np.asarray(normalized, dtype=np.float64))

    validation_standardized = (validation_values - node_center) / node_scale
    validation_clean = (
        validation_observed
        & np.isfinite(validation_standardized)
        & (np.abs(validation_standardized) <= outlier_z)
    )
    raw_val_delta = validation_standardized[1:] - validation_standardized[:-1]
    availability = validation_clean[1:] & validation_clean[:-1]
    innovations = (raw_val_delta - innovation_center) / innovation_scale
    native_background = np.where(availability, np.clip(innovations, -clip_z, clip_z), 0.0)
    resampled = np.zeros_like(native_background)
    for node, pool in enumerate(pools):
        rng = np.random.default_rng(_source_seed(resample_seed, source_id, node))
        draws = rng.choice(pool, size=len(resampled), replace=True)
        resampled[:, node] = np.where(availability[:, node], draws, 0.0)

    distance = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(distance, np.inf)
    fourth = np.sort(distance, axis=1)[:, 3]
    sigma_m = float(np.median(fourth))
    if not np.isfinite(sigma_m) or sigma_m <= 0.0:
        raise ValueError(f"{source_id} fourth-neighbor scale is invalid")
    calibration = {
        "train_rows": int(len(split.train)),
        "validation_rows_used": int(len(split.val) - 1),
        "test_rows_used": 0,
        "source_nodes": int(values.shape[1]),
        "train_calibrated_nodes": int(len(eligible)),
        "minimum_train_clean_innovation_pairs_per_node": minimum_pairs,
        "excluded_nodes": excluded,
        "native_validation_available_fraction": float(np.mean(availability)),
        "train_clean_pair_fraction": float(np.mean(train_pair_available)),
        "node_value_scale_median": float(np.median(node_scale)),
        "innovation_scale_median": float(np.median(innovation_scale)),
        "median_fourth_neighbor_distance_m": sigma_m,
    }
    return PreparedSpatialSource(
        source_id=source_id,
        channel=channel,
        node_ids=tuple(str(data.node_ids[node]) for node in eligible),
        source_node_indices=tuple(int(node) for node in eligible),
        coords_xy=coords,
        native_background=native_background,
        resampled_background=resampled,
        availability=availability,
        train_pair_availability_rate=train_pair_availability_rate,
        train_innovation_pools=tuple(pools),
        validation_steps=split.val[1:].copy(),
        sigma_m=sigma_m,
        calibration=calibration,
        native_change=_native_change_diagnostic(
            innovations, availability, coords, native_change_threshold
        ),
        train_raw_innovations=raw_train_delta.copy(),
        train_pair_available=train_pair_available.copy(),
        train_innovation_steps=train_innovation_steps,
    )


def _reflect(value: float, low: float, high: float) -> float:
    width = high - low
    if not np.isfinite(value) or not width > 0.0:
        raise ValueError("event reflection bounds are invalid")
    phase = (value - low) % (2.0 * width)
    return float(low + (phase if phase <= width else 2.0 * width - phase))


def generate_event_plan(
    coords: np.ndarray,
    steps: int,
    sigma_m: float,
    amplitude_sigma: float,
    event_config: Mapping[str, Any],
    *,
    seed: int,
) -> SpatialEventPlan:
    coords = np.asarray(coords, dtype=np.float64)
    duration = int(event_config["duration_steps"])
    period = int(event_config["period_steps"])
    first = int(event_config["first_start_step"])
    speed = float(event_config["motion_speed_sigma_per_step"]) * sigma_m
    if (
        coords.ndim != 2 or coords.shape[1] != 2 or steps < 2 or sigma_m <= 0.0
        or amplitude_sigma <= 0.0 or not 1 <= duration < period or first < 1
    ):
        raise ValueError("spatial event plan parameters changed")
    signal = np.zeros((steps, len(coords)), dtype=np.float64)
    active = np.zeros(steps, dtype=bool)
    centers = np.full((steps, 2), np.nan, dtype=np.float64)
    event_ids = np.full(steps, -1, dtype=np.int32)
    quadrants = ["inactive"] * steps
    low, high = np.min(coords, axis=0), np.max(coords, axis=0)
    midpoint = (low + high) / 2.0
    rng = np.random.default_rng(seed)
    event_id = 0
    for start in range(first, steps, period):
        stop = min(start + duration, steps)
        origin = coords[int(rng.integers(0, len(coords)))].copy()
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        velocity = speed * np.asarray((np.cos(angle), np.sin(angle)))
        sign = 1.0 if event_id % 2 == 0 else -1.0
        for step in range(start, stop):
            age = step - start
            center = np.asarray(
                [_reflect(origin[axis] + age * velocity[axis], low[axis], high[axis]) for axis in (0, 1)]
            )
            distance = np.linalg.norm(coords - center, axis=1)
            signal[step] = sign * amplitude_sigma * np.exp(-0.5 * np.square(distance / sigma_m))
            active[step] = True
            centers[step] = center
            event_ids[step] = event_id
            quadrants[step] = (
                ("x_low" if center[0] <= midpoint[0] else "x_high")
                + "_"
                + ("y_low" if center[1] <= midpoint[1] else "y_high")
            )
        event_id += 1
    if not np.any(active) or not np.all(np.isfinite(signal)):
        raise ValueError("spatial event plan contains no valid event")
    return SpatialEventPlan(
        signal=signal,
        active=active,
        centers_xy=centers,
        event_ids=event_ids,
        quadrants=tuple(quadrants),
        sigma_m=float(sigma_m),
        amplitude_sigma=float(amplitude_sigma),
        seed=int(seed),
    )


__all__ = [
    "PreparedSpatialSource",
    "SpatialEventPlan",
    "density_rosters",
    "generate_event_plan",
    "prepare_spatial_source",
]

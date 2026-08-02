"""Train/validation distribution audit for processed sensor graphs."""

from __future__ import annotations

from statistics import median
from typing import Iterable

import numpy as np

from autorole.data.types import SensorGraphData


def _channel_rows(x: np.ndarray, mask: np.ndarray, names: list[str]) -> list[dict]:
    rows = []
    for channel, name in enumerate(names):
        valid = (mask[..., channel] > 0) & np.isfinite(x[..., channel])
        values = x[..., channel][valid].astype(np.float64)
        if not values.size:
            rows.append({"channel": name, "observed": 0, "mean": None, "std": None})
            continue
        q05, q50, q95 = np.quantile(values, (0.05, 0.5, 0.95))
        rows.append(
            {
                "channel": name,
                "observed": int(values.size),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "q05": float(q05),
                "q50": float(q50),
                "q95": float(q95),
            }
        )
    return rows


def _segment_lengths(indices: np.ndarray, resets: set[int]) -> list[int]:
    starts = [0]
    for offset in range(1, len(indices)):
        if indices[offset] != indices[offset - 1] + 1 or int(indices[offset]) in resets:
            starts.append(offset)
    starts.append(len(indices))
    return [stop - start for start, stop in zip(starts[:-1], starts[1:])]


def _split_row(data: SensorGraphData, name: str, indices: np.ndarray) -> dict:
    x = np.asarray(data.x[indices], dtype=np.float32)
    mask = np.asarray(data.mask[indices], dtype=np.float32)
    groups = data.metadata.get("groups_by_time")
    selected_groups = [] if groups is None else [str(groups[int(index)]) for index in indices]
    resets = {int(value) for value in data.metadata.get("sequence_reset_indices", ())}
    lengths = _segment_lengths(indices, resets)
    row = {
        "split": name,
        "steps": int(len(indices)),
        "first_index": int(indices[0]),
        "last_index": int(indices[-1]),
        "timestamp_start": float(data.timestamps[indices[0]]),
        "timestamp_stop": float(data.timestamps[indices[-1]]),
        "missing_rate": float(np.mean(mask <= 0)),
        "segments": len(lengths),
        "segment_length_min": int(min(lengths)),
        "segment_length_median": float(median(lengths)),
        "segment_length_max": int(max(lengths)),
        "groups": sorted(set(selected_groups)),
        "group_count": len(set(selected_groups)),
        "channels": _channel_rows(x, mask, list(data.channel_names)),
    }
    event = data.labels.get("event")
    if event is not None:
        labels = np.asarray(event[indices], dtype=np.float32)
        per_node = labels.mean(axis=0).reshape(-1)
        row["event"] = {
            "positive_rate": float(labels.mean()),
            "positive_timestep_rate": float(np.mean(np.any(labels > 0, axis=1))),
            "node_rate_min": float(per_node.min()),
            "node_rate_median": float(np.median(per_node)),
            "node_rate_max": float(per_node.max()),
        }
    return row


def _drift(reference: dict, candidate: dict) -> dict:
    shifts = []
    channel_rows = []
    for left, right in zip(reference["channels"], candidate["channels"], strict=True):
        if left["mean"] is None or right["mean"] is None:
            shift = None
            ratio = None
        else:
            scale = max(float(left["std"]), 1e-8)
            shift = abs(float(right["mean"]) - float(left["mean"])) / scale
            ratio = float(right["std"]) / scale
            shifts.append(shift)
        channel_rows.append(
            {
                "channel": left["channel"],
                "standardized_mean_shift": shift,
                "std_ratio": ratio,
            }
        )
    event_delta = None
    if "event" in reference and "event" in candidate:
        event_delta = float(
            candidate["event"]["positive_rate"]
            - reference["event"]["positive_rate"]
        )
    return {
        "reference": reference["split"],
        "candidate": candidate["split"],
        "group_overlap": sorted(set(reference["groups"]) & set(candidate["groups"])),
        "missing_rate_delta": float(candidate["missing_rate"] - reference["missing_rate"]),
        "event_positive_rate_delta": event_delta,
        "standardized_mean_shift_mean": float(np.mean(shifts)) if shifts else None,
        "standardized_mean_shift_max": float(max(shifts)) if shifts else None,
        "channels": channel_rows,
    }


def audit_sensor_graph_splits(
    data: SensorGraphData, splits: Iterable[str] = ("train", "val")
) -> dict:
    """Summarize requested splits without implicitly inspecting held-out test."""

    if data.split is None:
        raise ValueError("split audit requires train/val/test indices")
    names = tuple(str(name) for name in splits)
    if not names or len(set(names)) != len(names):
        raise ValueError("split audit names must be non-empty and unique")
    unknown = set(names) - {"train", "val", "test"}
    if unknown:
        raise ValueError(f"unknown split names: {sorted(unknown)}")
    rows = []
    for name in names:
        indices = np.asarray(getattr(data.split, name), dtype=np.int64)
        if indices.ndim != 1 or not indices.size:
            raise ValueError(f"split {name} must be a non-empty vector")
        rows.append(_split_row(data, name, indices))
    reference = rows[0]
    return {
        "schema": "autorole.processed-split-audit.v1",
        "node_count": int(data.x.shape[1]),
        "channel_count": int(data.x.shape[2]),
        "splits": rows,
        "drift_from_first_split": [
            _drift(reference, candidate) for candidate in rows[1:]
        ],
    }


__all__ = ["audit_sensor_graph_splits"]

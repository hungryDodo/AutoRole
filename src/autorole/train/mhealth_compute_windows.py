"""Reset-safe MHEALTH windows and outer-train-only feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from autorole.data.mhealth import SEALED_SUBJECTS, SUBJECTS
from autorole.data.types import SensorGraphData


ACTIVITY_IDS = tuple(range(1, 13))
NODE_COUNT = 3
WINDOW_STEPS = 64
TEMPORAL_BINS = 8


@dataclass(frozen=True)
class MHealthComputeWindows:
    subjects: np.ndarray
    segments: np.ndarray
    ordinals: np.ndarray
    activity_ids: np.ndarray
    tiny_mean: np.ndarray
    tiny_std: np.ndarray
    tiny_delta: np.ndarray
    rich_mean: np.ndarray
    rich_std: np.ndarray
    rich_delta: np.ndarray

    def __post_init__(self) -> None:
        count = len(self.subjects)
        if (
            count == 0
            or self.segments.shape != (count,)
            or self.ordinals.shape != (count,)
            or self.activity_ids.shape != (count,)
            or self.tiny_mean.shape != (count, NODE_COUNT, 3)
            or self.tiny_std.shape != self.tiny_mean.shape
            or self.tiny_delta.shape != self.tiny_mean.shape
            or self.rich_mean.shape != (count, TEMPORAL_BINS, NODE_COUNT, 3)
            or self.rich_std.shape != self.rich_mean.shape
            or self.rich_delta.shape != self.rich_mean.shape
        ):
            raise ValueError("MHEALTH compute windows have inconsistent axes")
        for array in (
            self.tiny_mean,
            self.tiny_std,
            self.tiny_delta,
            self.rich_mean,
            self.rich_std,
            self.rich_delta,
        ):
            if not np.all(np.isfinite(array)):
                raise ValueError("MHEALTH compute window features must be finite")


@dataclass(frozen=True)
class ChannelStats:
    mean: np.ndarray
    scale: np.ndarray


def build_mhealth_compute_windows(data: SensorGraphData) -> MHealthComputeWindows:
    """Build non-overlapping windows without crossing subject, gap, or activity cuts."""

    if (
        data.metadata.get("dataset") != "mhealth"
        or tuple(data.metadata.get("opened_subjects", ())) != SUBJECTS
        or tuple(data.metadata.get("sealed_subjects", ())) != SEALED_SUBJECTS
        or data.metadata.get("sealed_subject_members_opened") is not False
        or data.x.shape[1] != NODE_COUNT
        or data.x.shape[2] < 3
    ):
        raise ValueError("MHEALTH adapter boundary changed")
    labels = np.asarray(data.labels["activity"])
    ranges = data.metadata.get("group_ranges")
    if not isinstance(ranges, list) or len(ranges) != len(SUBJECTS):
        raise ValueError("MHEALTH subject ranges are unavailable")
    window_values: list[np.ndarray] = []
    subjects: list[int] = []
    segments: list[int] = []
    ordinals: list[int] = []
    activities: list[int] = []
    segment_id = 0
    for group in ranges:
        subject = int(group["subject"])
        start, stop = int(group["start"]), int(group["stop"])
        if subject not in SUBJECTS or not 0 <= start < stop <= len(labels):
            raise ValueError("MHEALTH subject range is invalid")
        cursor = start
        while cursor < stop:
            while cursor < stop and int(labels[cursor]) == 0:
                cursor += 1
            if cursor == stop:
                break
            activity = int(labels[cursor])
            segment_start = cursor
            while cursor < stop and int(labels[cursor]) == activity:
                cursor += 1
            segment_stop = cursor
            for ordinal, point in enumerate(
                range(segment_start, segment_stop - WINDOW_STEPS + 1, WINDOW_STEPS)
            ):
                values = np.asarray(
                    data.x[point : point + WINDOW_STEPS, :, :3], dtype=np.float64
                )
                mask = np.asarray(data.mask[point : point + WINDOW_STEPS, :, :3])
                if values.shape != (WINDOW_STEPS, NODE_COUNT, 3) or not np.all(mask == 1):
                    raise ValueError("MHEALTH common accelerometer window is unavailable")
                window_values.append(values)
                subjects.append(subject)
                segments.append(segment_id)
                ordinals.append(ordinal)
                activities.append(activity)
            segment_id += 1
    if not window_values:
        raise ValueError("MHEALTH source produced no complete windows")
    values = np.stack(window_values)
    tiny_mean = values.mean(axis=1)
    tiny_std = values.std(axis=1)
    tiny_delta = np.abs(np.diff(values, axis=1)).mean(axis=1)
    binned = values.reshape(
        len(values), TEMPORAL_BINS, WINDOW_STEPS // TEMPORAL_BINS, NODE_COUNT, 3
    )
    result = MHealthComputeWindows(
        subjects=np.asarray(subjects, dtype=np.int16),
        segments=np.asarray(segments, dtype=np.int32),
        ordinals=np.asarray(ordinals, dtype=np.int32),
        activity_ids=np.asarray(activities, dtype=np.int16),
        tiny_mean=tiny_mean.astype(np.float32),
        tiny_std=values.std(axis=1).astype(np.float32),
        tiny_delta=tiny_delta.astype(np.float32),
        rich_mean=binned.mean(axis=2).astype(np.float32),
        rich_std=binned.std(axis=2).astype(np.float32),
        rich_delta=np.abs(np.diff(binned, axis=2)).mean(axis=2).astype(np.float32),
    )
    if tuple(sorted(set(result.activity_ids.tolist()))) != ACTIVITY_IDS:
        raise ValueError("MHEALTH window activity roster changed")
    return result


def fit_mhealth_channel_stats(
    data: SensorGraphData, train_subjects: Sequence[int]
) -> ChannelStats:
    row_subjects = np.empty(len(data.x), dtype=np.int16)
    for group in data.metadata["group_ranges"]:
        row_subjects[int(group["start"]) : int(group["stop"])] = int(group["subject"])
    labels = np.asarray(data.labels["activity"])
    rows = np.isin(row_subjects, tuple(train_subjects)) & (labels != 0)
    values = np.asarray(data.x[rows, :, :3], dtype=np.float64)
    if not len(values) or not np.all(np.asarray(data.mask[rows, :, :3]) == 1):
        raise ValueError("MHEALTH normalization rows are unavailable")
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    return ChannelStats(mean=mean, scale=np.where(scale > 1e-6, scale, 1.0))


def normalized_mhealth_compute_features(
    windows: MHealthComputeWindows, stats: ChannelStats, *, rich: bool
) -> np.ndarray:
    if rich:
        mean = (windows.rich_mean - stats.mean[None, None]) / stats.scale[None, None]
        std = windows.rich_std / stats.scale[None, None]
        delta = windows.rich_delta / stats.scale[None, None]
        joined = np.concatenate((mean, std, delta), axis=-1)
        return joined.transpose(0, 2, 1, 3).reshape(len(joined), NODE_COUNT, -1).astype(np.float32)
    mean = (windows.tiny_mean - stats.mean[None]) / stats.scale[None]
    std = windows.tiny_std / stats.scale[None]
    delta = windows.tiny_delta / stats.scale[None]
    return np.concatenate((mean, std, delta), axis=-1).astype(np.float32)


def mhealth_activity_labels(windows: MHealthComputeWindows) -> np.ndarray:
    lookup = {activity: index for index, activity in enumerate(ACTIVITY_IDS)}
    return np.asarray([lookup[int(value)] for value in windows.activity_ids], dtype=np.int64)


__all__ = [
    "ACTIVITY_IDS",
    "ChannelStats",
    "MHealthComputeWindows",
    "NODE_COUNT",
    "TEMPORAL_BINS",
    "WINDOW_STEPS",
    "build_mhealth_compute_windows",
    "fit_mhealth_channel_stats",
    "mhealth_activity_labels",
    "normalized_mhealth_compute_features",
]

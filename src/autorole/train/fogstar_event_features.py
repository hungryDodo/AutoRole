"""Reset-safe causal windows and fixed features for the FoG-STAR pilot."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autorole.data.fog_star import CHANNEL_NAMES, FogStarData, NODE_NAMES, SAMPLE_RATE_HZ


FEATURE_STATISTICS = (
    "observed_fraction", "mean", "standard_deviation", "root_mean_square",
    "first_difference_root_mean_square", "log_power_0_5_to_3_hz",
    "log_power_3_to_8_hz",
)
FEATURE_NAMES = tuple(
    f"{channel}:{statistic}"
    for channel in CHANNEL_NAMES
    for statistic in FEATURE_STATISTICS
)
ROUTER_STATISTICS = (
    "observed_fraction", "mean", "standard_deviation", "root_mean_square",
    "first_difference_root_mean_square",
)
ROUTER_FEATURE_NAMES = tuple(
    f"{channel}:{statistic}"
    for channel in CHANNEL_NAMES
    for statistic in ROUTER_STATISTICS
)
ROUTER_DOWNSAMPLE = 8


@dataclass(frozen=True)
class FogStarWindows:
    features: np.ndarray
    router_features: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    sessions: np.ndarray
    tasks: np.ndarray
    segment_ids: np.ndarray
    window_in_segment: np.ndarray
    end_timestamps: np.ndarray
    activities: np.ndarray
    severity: np.ndarray
    available: np.ndarray
    history_complete_fraction: np.ndarray
    target_complete_fraction: np.ndarray
    discarded_short_segments: int

    def __post_init__(self) -> None:
        count = len(self.labels)
        if self.features.shape != (count, len(NODE_NAMES), len(FEATURE_NAMES)):
            raise ValueError("FoG-STAR feature tensor shape changed")
        if self.router_features.shape != (
            count, len(NODE_NAMES), len(ROUTER_FEATURE_NAMES)
        ):
            raise ValueError("FoG-STAR router feature tensor shape changed")
        for value in (
            self.subjects, self.sessions, self.tasks, self.segment_ids,
            self.window_in_segment, self.end_timestamps, self.activities, self.severity,
        ):
            if value.shape != (count,):
                raise ValueError("FoG-STAR window metadata shape changed")
        for value in (
            self.available, self.history_complete_fraction, self.target_complete_fraction,
        ):
            if value.shape != (count, len(NODE_NAMES)):
                raise ValueError("FoG-STAR availability shape changed")
        if not np.all(np.isfinite(self.features)) or not np.all(
            np.isfinite(self.router_features)
        ):
            raise ValueError("FoG-STAR features must be finite")
        if not np.all(np.isin(self.labels, (0, 1))):
            raise ValueError("FoG-STAR window labels must be binary")


def _channel_features(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] != len(CHANNEL_NAMES):
        raise ValueError("FoG-STAR node window shape changed")
    if np.any(np.isinf(values)):
        raise ValueError("FoG-STAR source contains infinite sensor values")
    finite = np.isfinite(values)
    counts = finite.sum(axis=0)
    sums = np.where(finite, values, 0.0).sum(axis=0, dtype=np.float64)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    filled = np.where(finite, values, means).astype(np.float64)
    centered = filled - means
    standard_deviation = np.sqrt(np.mean(np.square(centered), axis=0))
    root_mean_square = np.sqrt(np.mean(np.square(filled), axis=0))
    if len(values) > 1:
        difference_rms = np.sqrt(np.mean(np.square(np.diff(filled, axis=0)), axis=0))
    else:
        difference_rms = np.zeros(len(CHANNEL_NAMES), dtype=np.float64)
    taper = np.hanning(len(values))[:, None]
    power = np.square(np.abs(np.fft.rfft(centered * taper, axis=0)))
    power /= max(float(np.square(taper[:, 0]).sum()), 1.0)
    frequencies = np.fft.rfftfreq(len(values), d=1.0 / SAMPLE_RATE_HZ)

    def band(left: float, right: float) -> np.ndarray:
        chosen = (frequencies >= left) & (frequencies < right)
        if not np.any(chosen):
            raise ValueError("FoG-STAR window is too short for frozen frequency bands")
        return np.log1p(power[chosen].mean(axis=0))

    statistics = np.stack((
        counts / len(values), means, standard_deviation, root_mean_square,
        difference_rms, band(0.5, 3.0), band(3.0, 8.0),
    ), axis=1)
    return statistics.reshape(-1).astype(np.float32)


def _router_channel_features(values: np.ndarray) -> np.ndarray:
    sampled = values[::ROUTER_DOWNSAMPLE]
    if sampled.ndim != 2 or sampled.shape[1] != len(CHANNEL_NAMES):
        raise ValueError("FoG-STAR router window shape changed")
    finite = np.isfinite(sampled)
    counts = finite.sum(axis=0)
    sums = np.where(finite, sampled, 0.0).sum(axis=0, dtype=np.float64)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    filled = np.where(finite, sampled, means).astype(np.float64)
    centered = filled - means
    standard_deviation = np.sqrt(np.mean(np.square(centered), axis=0))
    root_mean_square = np.sqrt(np.mean(np.square(filled), axis=0))
    difference_rms = np.sqrt(np.mean(np.square(np.diff(filled, axis=0)), axis=0))
    statistics = np.stack((
        counts / len(sampled), means, standard_deviation, root_mean_square, difference_rms,
    ), axis=1)
    return statistics.reshape(-1).astype(np.float32)


def build_fog_star_windows(
    data: FogStarData, *, history_samples: int = 120, stride_samples: int = 30,
    target_samples: int = 30, minimum_history_complete: float = 0.5,
    minimum_target_complete: float = 0.8,
) -> FogStarWindows:
    """Build windows ending at a causal decision cut without crossing reset units."""
    if (
        target_samples <= 0 or history_samples < target_samples or stride_samples <= 0
        or not 0.0 <= minimum_history_complete <= 1.0
        or not 0.0 <= minimum_target_complete <= 1.0
    ):
        raise ValueError("FoG-STAR window recipe is invalid")
    boundaries = np.concatenate((
        np.asarray([0]), np.flatnonzero(data.segment_ids[1:] != data.segment_ids[:-1]) + 1,
        np.asarray([len(data.segment_ids)]),
    ))
    rows: list[tuple[int, int, int]] = []
    discarded = 0
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        if right - left < history_samples:
            discarded += 1
            continue
        for offset, start in enumerate(range(
            int(left), int(right) - history_samples + 1, stride_samples,
        )):
            rows.append((start, start + history_samples, offset))
    if not rows:
        raise ValueError("FoG-STAR source has no complete causal windows")

    features: list[np.ndarray] = []
    router_features: list[np.ndarray] = []
    metadata: list[tuple[int, int, int, int, int, float, int, int]] = []
    labels: list[int] = []
    availability: list[np.ndarray] = []
    history_fractions: list[np.ndarray] = []
    target_fractions: list[np.ndarray] = []
    for start, end, offset in rows:
        values = data.values[start:end]
        complete = np.all(np.isfinite(values), axis=2)
        history_fraction = complete.mean(axis=0)
        target_fraction = complete[-target_samples:].mean(axis=0)
        history_fractions.append(history_fraction)
        target_fractions.append(target_fraction)
        availability.append(
            (history_fraction >= minimum_history_complete)
            & (target_fraction >= minimum_target_complete)
        )
        features.append(np.stack([
            _channel_features(values[:, node]) for node in range(len(NODE_NAMES))
        ]))
        router_features.append(np.stack([
            _router_channel_features(values[:, node]) for node in range(len(NODE_NAMES))
        ]))
        target = slice(end - target_samples, end)
        labels.append(int(np.any(data.fog[target] == 1)))
        activity_counts = np.bincount(data.activities[target], minlength=8)
        metadata.append((
            int(data.subjects[end - 1]), int(data.sessions[end - 1]),
            int(data.tasks[end - 1]), int(data.segment_ids[end - 1]), offset,
            float(data.timestamps[end - 1]), int(np.argmax(activity_counts)),
            int(np.max(data.severity[target])),
        ))
    columns = tuple(zip(*metadata, strict=True))
    return FogStarWindows(
        features=np.stack(features), router_features=np.stack(router_features),
        labels=np.asarray(labels, dtype=np.int8),
        subjects=np.asarray(columns[0], dtype=np.int16),
        sessions=np.asarray(columns[1], dtype=np.int16),
        tasks=np.asarray(columns[2], dtype=np.int8),
        segment_ids=np.asarray(columns[3], dtype=np.int32),
        window_in_segment=np.asarray(columns[4], dtype=np.int32),
        end_timestamps=np.asarray(columns[5], dtype=np.float64),
        activities=np.asarray(columns[6], dtype=np.int8),
        severity=np.asarray(columns[7], dtype=np.int8),
        available=np.stack(availability).astype(bool),
        history_complete_fraction=np.stack(history_fractions).astype(np.float32),
        target_complete_fraction=np.stack(target_fractions).astype(np.float32),
        discarded_short_segments=discarded,
    )


__all__ = [
    "FEATURE_NAMES", "FEATURE_STATISTICS", "ROUTER_DOWNSAMPLE", "ROUTER_FEATURE_NAMES",
    "ROUTER_STATISTICS", "FogStarWindows", "build_fog_star_windows",
]

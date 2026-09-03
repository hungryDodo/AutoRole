"""Causal block features for the Örebro native plume task."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autorole.data.orebro_3dsen import OrebroExperiment, RELEASE_END_S


FEATURES = (
    "mean_concentration",
    "population_variance",
    "bout_frequency",
    "variance_bout_rank_fusion",
)


@dataclass(frozen=True)
class OrebroSignalBlock:
    experiment_id: int
    block_index: int
    start_s: float
    end_s: float
    sample_count: int
    mean_concentration: np.ndarray
    population_variance: np.ndarray
    bout_amplitudes: tuple[np.ndarray, ...]


def _readonly(values: np.ndarray) -> np.ndarray:
    values.setflags(write=False)
    return values


def causal_ewma(values: np.ndarray, half_life_samples: float) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 1 or source.size == 0 or not np.all(np.isfinite(source)):
        raise ValueError("EWMA input must be a nonempty finite vector")
    if not np.isfinite(half_life_samples) or half_life_samples <= 0.0:
        raise ValueError("EWMA half life must be finite and positive")
    alpha = 1.0 - np.exp(np.log(0.5) / float(half_life_samples))
    result = np.empty_like(source)
    result[0] = source[0]
    for index in range(1, source.size):
        result[index] = (1.0 - alpha) * result[index - 1] + alpha * source[index]
    return result


def bout_amplitudes(
    values: np.ndarray,
    *,
    sample_rate_hz: float,
    raw_half_life_s: float,
    derivative_half_life_s: float,
) -> np.ndarray:
    """Port the author-release causal EWMA derivative excursion definition."""

    _, amplitudes = _bout_events(
        values,
        sample_rate_hz=sample_rate_hz,
        raw_half_life_s=raw_half_life_s,
        derivative_half_life_s=derivative_half_life_s,
    )
    return amplitudes


def _bout_events(
    values: np.ndarray,
    *,
    sample_rate_hz: float,
    raw_half_life_s: float,
    derivative_half_life_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return excursion end-sample indices and amplitudes from one continuous trace."""

    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError("sample rate must be finite and positive")
    smooth = causal_ewma(values, raw_half_life_s * sample_rate_hz)
    derivative = sample_rate_hz * np.diff(smooth)
    if derivative.size == 0:
        empty_indices = _readonly(np.empty(0, dtype=np.int64))
        return empty_indices, _readonly(np.empty(0, dtype=np.float64))
    filtered = causal_ewma(derivative, derivative_half_life_s * sample_rate_hz)
    positive = filtered >= 0.0
    changes = np.diff(positive.astype(np.int8))
    starts = np.flatnonzero(changes > 0)
    ends = np.flatnonzero(changes < 0)
    if starts.size == 0 or ends.size == 0:
        empty_indices = _readonly(np.empty(0, dtype=np.int64))
        return empty_indices, _readonly(np.empty(0, dtype=np.float64))
    if starts[0] > ends[0]:
        ends = ends[1:]
    count = min(starts.size, ends.size)
    starts = starts[:count]
    ends = ends[:count]
    valid = ends >= starts
    amplitudes = filtered[ends[valid]] - filtered[starts[valid]]
    if np.any(amplitudes < 0.0) or not np.all(np.isfinite(amplitudes)):
        raise ValueError("bout amplitudes are invalid")
    # Derivative index j corresponds to the interval ending at raw sample j + 1.
    end_samples = ends[valid].astype(np.int64, copy=False) + 1
    return (
        _readonly(end_samples),
        _readonly(amplitudes.astype(np.float64, copy=False)),
    )


def build_signal_blocks(
    experiment: OrebroExperiment,
    *,
    window_seconds: int,
    minimum_sample_coverage: float,
    raw_half_life_s: float,
    derivative_half_life_s: float,
) -> tuple[OrebroSignalBlock, ...]:
    if window_seconds <= 0 or 600 % int(window_seconds) != 0:
        raise ValueError("window size must be a positive divisor of the baseline duration")
    if not 0.0 < minimum_sample_coverage <= 1.0:
        raise ValueError("minimum sample coverage must be in (0, 1]")
    timestamps = experiment.timestamps_s
    concentration = experiment.concentration_ppm.astype(np.float64)
    sample_rate_hz = 2.0
    within_protocol = timestamps < RELEASE_END_S
    protocol_timestamps = timestamps[within_protocol]
    protocol_values = concentration[within_protocol]
    continuous_bouts = tuple(
        _bout_events(
            protocol_values[:, node],
            sample_rate_hz=sample_rate_hz,
            raw_half_life_s=raw_half_life_s,
            derivative_half_life_s=derivative_half_life_s,
        )
        for node in range(protocol_values.shape[1])
    )
    blocks: list[OrebroSignalBlock] = []
    for block_index, start in enumerate(np.arange(0.0, RELEASE_END_S, window_seconds)):
        end = float(start + window_seconds)
        selected = (timestamps >= start) & (timestamps < end)
        count = int(np.count_nonzero(selected))
        required = int(np.ceil(window_seconds * sample_rate_hz * minimum_sample_coverage))
        if count < required:
            break
        values = concentration[selected]
        amplitudes = []
        for end_samples, node_amplitudes in continuous_bouts:
            event_times = protocol_timestamps[end_samples]
            in_block = (event_times >= start) & (event_times < end)
            amplitudes.append(_readonly(node_amplitudes[in_block].copy()))
        blocks.append(
            OrebroSignalBlock(
                experiment_id=experiment.condition.experiment_id,
                block_index=block_index,
                start_s=float(start),
                end_s=end,
                sample_count=count,
                mean_concentration=_readonly(np.mean(values, axis=0)),
                population_variance=_readonly(np.var(values, axis=0)),
                bout_amplitudes=tuple(amplitudes),
            )
        )
    return tuple(blocks)


def average_tie_rank(values: np.ndarray) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    if source.shape != (27,) or not np.all(np.isfinite(source)):
        raise ValueError("rank input must be a finite 27-node vector")
    order = np.argsort(source, kind="stable")
    ranks = np.empty(27, dtype=np.float64)
    cursor = 0
    while cursor < 27:
        end = cursor + 1
        while end < 27 and source[order[end]] == source[order[cursor]]:
            end += 1
        ranks[order[cursor:end]] = 0.5 * (cursor + end - 1)
        cursor = end
    return ranks / 26.0


def feature_values(
    block: OrebroSignalBlock,
    mechanism: str,
    *,
    bout_threshold: float,
    variance_weight: float,
) -> np.ndarray:
    if mechanism not in FEATURES:
        raise ValueError(f"unsupported Örebro feature: {mechanism}")
    if mechanism == "mean_concentration":
        values = block.mean_concentration
    elif mechanism == "population_variance":
        values = block.population_variance
    else:
        counts = np.asarray(
            [np.count_nonzero(item > bout_threshold) for item in block.bout_amplitudes],
            dtype=np.float64,
        )
        if mechanism == "bout_frequency":
            values = counts * (60.0 / (block.end_s - block.start_s))
        else:
            if not 0.0 <= variance_weight <= 1.0:
                raise ValueError("variance fusion weight must be in [0, 1]")
            values = variance_weight * average_tie_rank(block.population_variance) + (
                1.0 - variance_weight
            ) * average_tie_rank(counts)
    result = np.asarray(values, dtype=np.float64).copy()
    if result.shape != (27,) or not np.all(np.isfinite(result)):
        raise ValueError("Örebro feature vector is invalid")
    return _readonly(result)


def feature_compute_ops(mechanism: str, sample_count: int, node_count: int) -> int:
    factors = {
        "mean_concentration": 1,
        "population_variance": 3,
        "bout_frequency": 9,
        "variance_bout_rank_fusion": 13,
    }
    if mechanism not in factors or sample_count < 0 or node_count < 0:
        raise ValueError("invalid feature compute accounting input")
    return int(factors[mechanism] * sample_count * node_count)


__all__ = [
    "FEATURES",
    "OrebroSignalBlock",
    "average_tie_rank",
    "bout_amplitudes",
    "build_signal_blocks",
    "causal_ewma",
    "feature_compute_ops",
    "feature_values",
]

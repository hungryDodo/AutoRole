"""Train-only linear field belief for the bounded P1R Task-A audit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from autorole.data.types import SensorGraphData, validated_split_info


def _regularized_covariance(rows: np.ndarray, *, shrinkage: float = 0.15) -> np.ndarray:
    if rows.ndim != 2 or not len(rows):
        raise ValueError("covariance rows must be a non-empty matrix")
    covariance = rows.T @ rows / float(len(rows))
    diagonal = np.diag(np.diag(covariance))
    covariance = (1.0 - shrinkage) * covariance + shrinkage * diagonal
    scale = max(float(np.mean(np.diag(covariance))), 1e-6)
    covariance += np.eye(covariance.shape[0], dtype=np.float64) * scale * 1e-6
    return (covariance + covariance.T) * 0.5


def _consecutive_pairs(indices: np.ndarray, reset_steps: set[int]) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.sort(np.asarray(indices, dtype=np.int64))
    if len(ordered) < 2:
        raise ValueError("state-space fit needs at least two train steps")
    current = ordered[1:]
    valid = (current == ordered[:-1] + 1) & ~np.isin(current, tuple(reset_steps))
    if not np.any(valid):
        raise ValueError("state-space fit has no consecutive train pairs")
    return ordered[:-1][valid], current[valid]


@dataclass(frozen=True)
class LinearFieldModel:
    node_mean: np.ndarray
    alpha: np.ndarray
    initial_covariance: np.ndarray
    process_covariance: np.ndarray
    availability: np.ndarray
    measurement_noise: np.ndarray

    def __post_init__(self) -> None:
        nodes, channels = self.node_mean.shape
        if (
            self.alpha.shape != (channels,)
            or self.initial_covariance.shape != (channels, nodes, nodes)
            or self.process_covariance.shape != (channels, nodes, nodes)
            or self.availability.shape != (nodes, channels)
            or self.measurement_noise.shape != (channels,)
        ):
            raise ValueError("linear field model arrays are inconsistent")
        arrays = (
            self.node_mean,
            self.alpha,
            self.initial_covariance,
            self.process_covariance,
            self.availability,
            self.measurement_noise,
        )
        if any(not np.all(np.isfinite(value)) for value in arrays):
            raise ValueError("linear field model must be finite")
        if np.any(self.measurement_noise <= 0) or np.any(self.availability < 0):
            raise ValueError("linear field model noise/availability is invalid")

    @property
    def node_count(self) -> int:
        return int(self.node_mean.shape[0])

    @property
    def channel_count(self) -> int:
        return int(self.node_mean.shape[1])


def fit_linear_field_model(data: SensorGraphData) -> LinearFieldModel:
    """Fit scalar temporal dynamics and spatial residual covariance on train only."""

    normalized = data.normalized_copy()
    x = normalized.x.astype(np.float64)
    mask = normalized.mask.astype(bool)
    split = validated_split_info(normalized.split, len(x))
    reset_steps = {int(value) for value in data.metadata.get("sequence_reset_indices", [0])}
    previous, current = _consecutive_pairs(split.train, reset_steps)
    train_mask = mask[split.train]
    counts = train_mask.sum(axis=0)
    node_mean = np.divide(
        (x[split.train] * train_mask).sum(axis=0),
        counts,
        out=np.zeros(x.shape[1:], dtype=np.float64),
        where=counts > 0,
    )
    availability = train_mask.mean(axis=0)
    channels = x.shape[2]
    initial: list[np.ndarray] = []
    process: list[np.ndarray] = []
    alpha = np.zeros(channels, dtype=np.float64)
    noise = np.zeros(channels, dtype=np.float64)
    for channel in range(channels):
        train_deviation = np.where(
            train_mask[:, :, channel],
            x[split.train, :, channel] - node_mean[:, channel],
            0.0,
        )
        prior_covariance = _regularized_covariance(train_deviation)
        pair_mask = mask[previous, :, channel] & mask[current, :, channel]
        previous_deviation = x[previous, :, channel] - node_mean[:, channel]
        current_deviation = x[current, :, channel] - node_mean[:, channel]
        denominator = float(np.sum(np.where(pair_mask, previous_deviation**2, 0.0)))
        numerator = float(
            np.sum(np.where(pair_mask, previous_deviation * current_deviation, 0.0))
        )
        alpha[channel] = float(np.clip(numerator / max(denominator, 1e-12), -0.995, 0.995))
        residual = np.where(
            pair_mask,
            current_deviation - alpha[channel] * previous_deviation,
            0.0,
        )
        process_covariance = _regularized_covariance(residual)
        initial.append(prior_covariance)
        process.append(process_covariance)
        noise[channel] = max(
            float(np.median(np.diag(process_covariance))) * 1e-3,
            1e-6,
        )
    return LinearFieldModel(
        node_mean=node_mean,
        alpha=alpha,
        initial_covariance=np.stack(initial),
        process_covariance=np.stack(process),
        availability=availability,
        measurement_noise=noise,
    )


def greedy_covariance_selection(
    covariance: np.ndarray,
    availability: np.ndarray,
    measurement_noise: np.ndarray,
    count: int,
    *,
    eligible_nodes: Iterable[int] | None = None,
    target_nodes: Iterable[int] | None = None,
) -> np.ndarray:
    """Greedily maximize expected posterior trace reduction without current values."""

    channels, nodes, other = covariance.shape
    if other != nodes or availability.shape != (nodes, channels):
        raise ValueError("selection covariance/availability dimensions are inconsistent")
    eligible = np.arange(nodes, dtype=np.int64) if eligible_nodes is None else np.unique(
        np.fromiter(eligible_nodes, dtype=np.int64)
    )
    targets = np.arange(nodes, dtype=np.int64) if target_nodes is None else np.unique(
        np.fromiter(target_nodes, dtype=np.int64)
    )
    if count <= 0 or count > len(eligible) or not len(targets):
        raise ValueError("selection count or node roster is invalid")
    if np.any(eligible < 0) or np.any(eligible >= nodes) or np.any(targets < 0) or np.any(targets >= nodes):
        raise ValueError("selection node roster is out of range")
    work = np.asarray(covariance, dtype=np.float64).copy()
    selected: list[int] = []
    remaining = set(int(value) for value in eligible)
    for _ in range(count):
        scored: list[tuple[float, int]] = []
        for node in sorted(remaining):
            reduction = 0.0
            for channel in range(channels):
                column = work[channel, :, node]
                denominator = float(work[channel, node, node] + measurement_noise[channel])
                reduction += float(availability[node, channel]) * float(
                    np.dot(column[targets], column[targets]) / max(denominator, 1e-12)
                )
            scored.append((-reduction, node))
        _, chosen = min(scored)
        selected.append(chosen)
        remaining.remove(chosen)
        for channel in range(channels):
            probability = float(availability[chosen, channel])
            column = work[channel, :, chosen].copy()
            denominator = float(work[channel, chosen, chosen] + measurement_noise[channel])
            work[channel] -= probability * np.outer(column, column) / max(denominator, 1e-12)
            work[channel] = (work[channel] + work[channel].T) * 0.5
    return np.asarray(selected, dtype=np.int64)


class LinearFieldRuntime:
    """Causal belief whose age resets only after a selected measurement is available."""

    def __init__(self, model: LinearFieldModel, *, reset_steps: Iterable[int] = ()) -> None:
        self.model = model
        self.reset_steps = {int(value) for value in reset_steps}
        self.last_step: int | None = None
        self.age = np.zeros(model.node_count, dtype=np.int64)
        self._mean = model.node_mean.copy()
        self._covariance = model.initial_covariance.copy()
        self._pending_step: int | None = None

    def _reset(self) -> None:
        self.age.fill(0)
        self._mean = self.model.node_mean.copy()
        self._covariance = self.model.initial_covariance.copy()

    def begin_step(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        if self._pending_step is not None:
            raise RuntimeError("previous state-space step was not observed")
        reset = self.last_step is None or step != self.last_step + 1 or step in self.reset_steps
        if reset:
            self._reset()
        else:
            self.age += 1
            self._mean = self.model.node_mean + (
                self._mean - self.model.node_mean
            ) * self.model.alpha[None, :]
            self._covariance = (
                self._covariance * self.model.alpha[:, None, None] ** 2
                + self.model.process_covariance
            )
        self._pending_step = int(step)
        return self._mean.copy(), self._covariance.copy()

    def select(
        self,
        count: int,
        *,
        eligible_nodes: Iterable[int] | None = None,
        target_nodes: Iterable[int] | None = None,
    ) -> np.ndarray:
        if self._pending_step is None:
            raise RuntimeError("begin_step must precede selection")
        return greedy_covariance_selection(
            self._covariance,
            self.model.availability,
            self.model.measurement_noise,
            count,
            eligible_nodes=eligible_nodes,
            target_nodes=target_nodes,
        )

    def observe(
        self,
        current: np.ndarray,
        observed: np.ndarray,
        reporters: np.ndarray,
    ) -> np.ndarray:
        if self._pending_step is None:
            raise RuntimeError("begin_step must precede observation")
        reporters = np.asarray(reporters, dtype=np.int64)
        if reporters.ndim != 1 or len(np.unique(reporters)) != len(reporters):
            raise ValueError("reporters must be a unique one-dimensional roster")
        if current.shape != self.model.node_mean.shape or observed.shape != current.shape:
            raise ValueError("current measurement arrays are inconsistent")
        delivered = np.zeros(self.model.node_count, dtype=bool)
        for reporter in reporters:
            for channel in range(self.model.channel_count):
                if not observed[reporter, channel]:
                    continue
                column = self._covariance[channel, :, reporter].copy()
                denominator = float(
                    self._covariance[channel, reporter, reporter]
                    + self.model.measurement_noise[channel]
                )
                gain = column / max(denominator, 1e-12)
                self._mean[:, channel] += gain * (
                    current[reporter, channel] - self._mean[reporter, channel]
                )
                self._covariance[channel] -= np.outer(column, column) / max(
                    denominator, 1e-12
                )
                self._covariance[channel] = (
                    self._covariance[channel] + self._covariance[channel].T
                ) * 0.5
                self._mean[reporter, channel] = current[reporter, channel]
                delivered[reporter] = True
        for reporter in reporters:
            available = observed[reporter]
            self._mean[reporter, available] = current[reporter, available]
        self.age[delivered] = 0
        self.last_step = self._pending_step
        self._pending_step = None
        return self._mean.copy()


__all__ = [
    "LinearFieldModel",
    "LinearFieldRuntime",
    "fit_linear_field_model",
    "greedy_covariance_selection",
]

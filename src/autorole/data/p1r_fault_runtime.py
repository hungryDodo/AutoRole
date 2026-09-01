"""Causal robust field filter and train-only innovation calibration for Task B."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from autorole.data.p1r_state_space import LinearFieldModel, fit_linear_field_model
from autorole.data.types import SensorGraphData, validated_split_info


@dataclass(frozen=True)
class FaultRuntimeModel:
    field: LinearFieldModel
    innovation_scale: np.ndarray
    innovation_threshold: float

    def __post_init__(self) -> None:
        if self.innovation_scale.shape != self.field.node_mean.shape:
            raise ValueError("fault-runtime innovation scale shape is invalid")
        if (
            not np.all(np.isfinite(self.innovation_scale))
            or np.any(self.innovation_scale <= 0)
            or not np.isfinite(self.innovation_threshold)
            or self.innovation_threshold <= 0
        ):
            raise ValueError("fault-runtime calibration is invalid")


def fit_fault_runtime_model(
    data: SensorGraphData, *, threshold_quantile: float = 0.99
) -> FaultRuntimeModel:
    """Fit one-step innovation scales and a global threshold on train only."""

    if not 0.9 <= threshold_quantile < 1.0:
        raise ValueError("innovation threshold quantile is outside the frozen range")
    normalized = data.normalized_copy()
    x = normalized.x.astype(np.float64)
    mask = normalized.mask.astype(bool)
    split = validated_split_info(normalized.split, len(x))
    field = fit_linear_field_model(data)
    resets = {int(value) for value in data.metadata.get("sequence_reset_indices", [0])}
    ordered = np.sort(np.asarray(split.train, dtype=np.int64))
    previous = ordered[:-1]
    current = ordered[1:]
    consecutive = (current == previous + 1) & ~np.isin(current, tuple(resets))
    previous, current = previous[consecutive], current[consecutive]
    if not len(current):
        raise ValueError("fault-runtime calibration has no consecutive train pairs")
    predicted = field.node_mean[None, :, :] + (
        x[previous] - field.node_mean[None, :, :]
    ) * field.alpha[None, None, :]
    valid = mask[previous] & mask[current]
    residual = x[current] - predicted
    nodes, channels = x.shape[1:]
    scale = np.zeros((nodes, channels), dtype=np.float64)
    standardized: list[np.ndarray] = []
    for node in range(nodes):
        for channel in range(channels):
            sample = residual[:, node, channel][valid[:, node, channel]]
            fallback = float(
                np.sqrt(
                    max(
                        field.process_covariance[channel, node, node]
                        + field.measurement_noise[channel],
                        1e-12,
                    )
                )
            )
            if len(sample):
                median = float(np.median(sample))
                robust = float(np.median(np.abs(sample - median)) / 0.6744897501960817)
                scale[node, channel] = max(robust, fallback * 0.1, 1e-4)
                standardized.append(np.abs(sample) / scale[node, channel])
            else:
                scale[node, channel] = max(fallback, 1e-4)
    values = np.concatenate(standardized) if standardized else np.asarray([], dtype=np.float64)
    if not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("fault-runtime calibration has no finite innovations")
    threshold = max(2.0, float(np.quantile(values, threshold_quantile)))
    return FaultRuntimeModel(field, scale, threshold)


class RobustFieldRuntime:
    """Trusted causal runtime using only prior state and selected current samples."""

    BELIEF_DECAY = 0.995
    EVIDENCE_MEMORY = 0.70

    def __init__(self, model: FaultRuntimeModel, *, reset_steps: Iterable[int] = ()) -> None:
        self.model = model
        self.reset_steps = {int(value) for value in reset_steps}
        self.last_step: int | None = None
        self.fault_belief = np.zeros(model.field.node_count, dtype=np.float64)
        self.probe_age = np.zeros(model.field.node_count, dtype=np.int64)
        self._mean = model.field.node_mean.copy()
        self._covariance = model.field.initial_covariance.copy()
        self._pending_step: int | None = None
        self.last_reset = True

    def _reset(self) -> None:
        self.fault_belief.fill(0.0)
        self.probe_age.fill(0)
        self._mean = self.model.field.node_mean.copy()
        self._covariance = self.model.field.initial_covariance.copy()

    def begin_step(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        if self._pending_step is not None:
            raise RuntimeError("previous fault-runtime step was not observed")
        reset = self.last_step is None or step != self.last_step + 1 or step in self.reset_steps
        self.last_reset = reset
        if reset:
            self._reset()
        else:
            self.fault_belief *= self.BELIEF_DECAY
            self.probe_age += 1
            field = self.model.field
            self._mean = field.node_mean + (
                self._mean - field.node_mean
            ) * field.alpha[None, :]
            self._covariance = (
                self._covariance * field.alpha[:, None, None] ** 2
                + field.process_covariance
            )
        self._pending_step = int(step)
        return self._mean.copy(), self._covariance.copy()

    def information_scores(self) -> np.ndarray:
        if self._pending_step is None:
            raise RuntimeError("begin_step must precede information scoring")
        field = self.model.field
        output = np.zeros(field.node_count, dtype=np.float64)
        for node in range(field.node_count):
            for channel in range(field.channel_count):
                column = self._covariance[channel, :, node]
                denominator = float(
                    self._covariance[channel, node, node]
                    + field.measurement_noise[channel]
                )
                output[node] += float(field.availability[node, channel]) * float(
                    np.dot(column, column) / max(denominator, 1e-12)
                )
        return output

    def ranking(self, *, use_fault_belief: bool) -> np.ndarray:
        information = self.information_scores()
        scaled = information / max(float(np.max(information)), 1e-12)
        if use_fault_belief:
            scaled = (
                scaled
                - 2.0 * self.fault_belief
                + 0.03 * np.minimum(self.probe_age, 20)
            )
        return np.argsort(-scaled, kind="stable")

    def observe(
        self,
        current: np.ndarray,
        observed: np.ndarray,
        reporters: np.ndarray,
        *,
        robust: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update after the reporter roster is fixed; return prediction and post belief."""

        if self._pending_step is None:
            raise RuntimeError("begin_step must precede observation")
        field = self.model.field
        current = np.asarray(current, dtype=np.float64)
        observed = np.asarray(observed, dtype=bool)
        reporters = np.asarray(reporters, dtype=np.int64)
        if (
            current.shape != field.node_mean.shape
            or observed.shape != current.shape
            or reporters.ndim != 1
            or len(np.unique(reporters)) != len(reporters)
            or np.any(reporters < 0)
            or np.any(reporters >= field.node_count)
        ):
            raise ValueError("fault-runtime observation is invalid")
        for reporter in reporters:
            valid_channels = np.flatnonzero(observed[reporter])
            if not len(valid_channels):
                evidence = 1.0
            else:
                standardized = np.abs(
                    current[reporter, valid_channels]
                    - self._mean[reporter, valid_channels]
                ) / self.model.innovation_scale[reporter, valid_channels]
                ratio = float(np.max(standardized) / self.model.innovation_threshold)
                evidence = float(np.clip(ratio, 0.0, 1.0))
            self.fault_belief[reporter] = (
                self.EVIDENCE_MEMORY * self.fault_belief[reporter]
                + (1.0 - self.EVIDENCE_MEMORY) * evidence
            )
            self.probe_age[reporter] = 0
            for channel in valid_channels:
                column = self._covariance[channel, :, reporter].copy()
                denominator = float(
                    self._covariance[channel, reporter, reporter]
                    + field.measurement_noise[channel]
                )
                innovation = float(current[reporter, channel] - self._mean[reporter, channel])
                if robust:
                    bound = (
                        self.model.innovation_threshold
                        * self.model.innovation_scale[reporter, channel]
                    )
                    innovation = float(np.clip(innovation, -bound, bound))
                self._mean[:, channel] += column / max(denominator, 1e-12) * innovation
                self._covariance[channel] -= np.outer(column, column) / max(
                    denominator, 1e-12
                )
                self._covariance[channel] = (
                    self._covariance[channel] + self._covariance[channel].T
                ) * 0.5
                if not robust:
                    self._mean[reporter, channel] = current[reporter, channel]
        self.last_step = self._pending_step
        self._pending_step = None
        return self._mean.copy(), self.fault_belief.copy()


__all__ = [
    "FaultRuntimeModel",
    "RobustFieldRuntime",
    "fit_fault_runtime_model",
]

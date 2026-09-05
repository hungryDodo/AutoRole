"""Bounded joint receiver-posterior approximations for Intel diagnostics.

The state is a mixture of full Kalman mean/covariance components.  It uses only
past attempted measurements and, when enabled, application receipts that became
visible at an earlier decision cut.  It never consumes a current transport
outcome.  Component reduction is deterministic assumed-density compression,
not an exact filter or an optimal policy.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Sequence

import numpy as np

from autorole.data.intel_delivery_receipt_belief import (
    application_receipt_absence_probability,
)
from autorole.data.intel_dynamic_receiver_teacher import dynamic_receiver_marginal
from autorole.data.intel_event_model import IntelEventModel, kalman_update


POSTERIOR_RECEIPT_MODES = ("paid_receipt_ignored", "paid_receipt_visible")


def _readonly_vector(value: np.ndarray | Sequence[float]) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).copy()
    result.setflags(write=False)
    return result


def _readonly_matrix(value: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class JointGaussianComponent:
    mass: float
    mean: np.ndarray
    covariance: np.ndarray
    latest_generation: np.ndarray

    def __post_init__(self) -> None:
        mean = _readonly_vector(self.mean)
        covariance = _readonly_matrix(self.covariance)
        latest = _readonly_vector(self.latest_generation)
        nodes = len(mean)
        if (
            not math.isfinite(self.mass)
            or self.mass <= 0.0
            or mean.shape != (nodes,)
            or covariance.shape != (nodes, nodes)
            or latest.shape != (nodes,)
            or nodes < 1
            or not np.all(np.isfinite(mean))
            or not np.all(np.isfinite(covariance))
            or not np.all(np.isfinite(latest))
            or not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-10)
            or np.min(np.linalg.eigvalsh(covariance)) < -1e-9
        ):
            raise ValueError("Intel joint Gaussian component is invalid")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "latest_generation", latest)


@dataclass(frozen=True)
class JointReceiverPosterior:
    components: tuple[JointGaussianComponent, ...]
    maximum_components: int

    def __post_init__(self) -> None:
        if (
            type(self.maximum_components) is not int
            or self.maximum_components < 1
            or not self.components
            or len(self.components) > self.maximum_components
            or any(not isinstance(row, JointGaussianComponent) for row in self.components)
            or len({len(row.mean) for row in self.components}) != 1
            or not math.isclose(
                sum(row.mass for row in self.components), 1.0,
                rel_tol=1e-12, abs_tol=1e-12,
            )
        ):
            raise ValueError("Intel joint receiver posterior is invalid")

    @property
    def node_count(self) -> int:
        return len(self.components[0].mean)


@dataclass(frozen=True)
class JointReceiptObservation:
    node_index: int
    generation_ordinal: int
    normalized_value: float
    forward_delivery_probability: float
    reverse_delivery_probability: float
    receipt_arrived: bool

    def __post_init__(self) -> None:
        probabilities = (
            self.forward_delivery_probability, self.reverse_delivery_probability,
        )
        if (
            type(self.node_index) is not int
            or self.node_index < 0
            or type(self.generation_ordinal) is not int
            or self.generation_ordinal < 0
            or not math.isfinite(self.normalized_value)
            or any(not math.isfinite(value) or not 0.0 <= value <= 1.0
                   for value in probabilities)
            or type(self.receipt_arrived) is not bool
        ):
            raise ValueError("Intel joint receipt observation is invalid")


def initial_joint_receiver_posterior(
    model: IntelEventModel, maximum_components: int,
) -> JointReceiverPosterior:
    if not isinstance(model, IntelEventModel):
        raise TypeError("model must be IntelEventModel")
    return JointReceiverPosterior((JointGaussianComponent(
        1.0,
        np.zeros(model.node_count, dtype=np.float64),
        model.initial_covariance,
        np.full(model.node_count, -1.0, dtype=np.float64),
    ),), maximum_components)


def _component_digest(row: JointGaussianComponent) -> str:
    digest = hashlib.sha256()
    for value in (row.mean, row.covariance, row.latest_generation):
        digest.update(np.asarray(value, dtype="<f8").tobytes(order="C"))
    return digest.hexdigest()


def _collapse(rows: Sequence[JointGaussianComponent]) -> JointGaussianComponent:
    total = float(sum(row.mass for row in rows))
    mean = sum((row.mass * row.mean for row in rows), np.zeros_like(rows[0].mean)) / total
    covariance = np.zeros_like(rows[0].covariance)
    latest = np.zeros_like(rows[0].latest_generation)
    for row in rows:
        delta = row.mean - mean
        covariance += row.mass * (row.covariance + np.outer(delta, delta))
        latest += row.mass * row.latest_generation
    return JointGaussianComponent(total, mean, covariance / total, latest / total)


def _reduce(
    rows: Sequence[JointGaussianComponent], maximum_components: int,
) -> JointReceiverPosterior:
    if not rows or maximum_components < 1:
        raise ValueError("Intel joint posterior reduction is invalid")
    total = float(sum(row.mass for row in rows))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Intel joint posterior has invalid total mass")
    normalized = [JointGaussianComponent(
        row.mass / total, row.mean, row.covariance, row.latest_generation,
    ) for row in rows if row.mass / total > 1e-15]
    normalized.sort(key=lambda row: (-row.mass, _component_digest(row)))
    if len(normalized) > maximum_components:
        if maximum_components == 1:
            normalized = [_collapse(normalized)]
        else:
            normalized = [
                *normalized[: maximum_components - 1],
                _collapse(normalized[maximum_components - 1 :]),
            ]
    total = float(sum(row.mass for row in normalized))
    final = tuple(JointGaussianComponent(
        row.mass / total, row.mean, row.covariance, row.latest_generation,
    ) for row in normalized)
    return JointReceiverPosterior(final, maximum_components)


def predict_joint_receiver_posterior(
    posterior: JointReceiverPosterior, model: IntelEventModel,
) -> JointReceiverPosterior:
    if not isinstance(posterior, JointReceiverPosterior) or not isinstance(model, IntelEventModel):
        raise TypeError("joint posterior prediction uses frozen types")
    if posterior.node_count != model.node_count:
        raise ValueError("joint posterior/model roster changed")
    return JointReceiverPosterior(tuple(JointGaussianComponent(
        row.mass, model.predict(row.mean), model.predict_covariance(row.covariance),
        row.latest_generation,
    ) for row in posterior.components), posterior.maximum_components)


def condition_joint_on_measurement(
    posterior: JointReceiverPosterior, *, node_index: int,
    generation_ordinal: int, normalized_value: float, delivery_probability: float,
    model: IntelEventModel,
) -> JointReceiverPosterior:
    if (
        not isinstance(posterior, JointReceiverPosterior)
        or not isinstance(model, IntelEventModel)
        or posterior.node_count != model.node_count
        or type(node_index) is not int
        or not 0 <= node_index < posterior.node_count
        or type(generation_ordinal) is not int
        or generation_ordinal < 0
        or not math.isfinite(normalized_value)
        or not math.isfinite(delivery_probability)
        or not 0.0 <= delivery_probability <= 1.0
    ):
        raise ValueError("joint posterior measurement input is invalid")
    if delivery_probability <= 1e-15:
        return posterior
    branches: list[JointGaussianComponent] = []
    nodes = np.asarray((node_index,), dtype=np.int64)
    measurements = np.asarray((normalized_value,), dtype=np.float64)
    noise = model.measurement_variance[nodes]
    for row in posterior.components:
        updated_mean, updated_covariance = kalman_update(
            row.mean, row.covariance, nodes, measurements, noise,
        )
        latest = row.latest_generation.copy()
        latest[node_index] = float(generation_ordinal)
        branches.append(JointGaussianComponent(
            row.mass * delivery_probability, updated_mean, updated_covariance, latest,
        ))
        failure_mass = row.mass * (1.0 - delivery_probability)
        if failure_mass > 1e-15:
            branches.append(JointGaussianComponent(
                failure_mass, row.mean, row.covariance, row.latest_generation,
            ))
    return _reduce(branches, posterior.maximum_components)


def condition_joint_on_receipt_round(
    posterior: JointReceiverPosterior,
    observations: Sequence[JointReceiptObservation], *, mode: str,
    model: IntelEventModel,
) -> JointReceiverPosterior:
    if mode not in POSTERIOR_RECEIPT_MODES:
        raise ValueError("joint posterior receipt mode is invalid")
    rows = tuple(observations)
    if any(not isinstance(row, JointReceiptObservation) for row in rows):
        raise TypeError("receipt observations must use the frozen type")
    if len({row.node_index for row in rows}) != len(rows):
        raise ValueError("joint receipt round contains duplicate nodes")
    result = posterior
    for row in sorted(rows, key=lambda item: item.node_index):
        probability = row.forward_delivery_probability
        if mode == "paid_receipt_visible":
            probability = (1.0 if row.receipt_arrived else
                           application_receipt_absence_probability(
                               row.forward_delivery_probability,
                               row.reverse_delivery_probability,
                           ))
        result = condition_joint_on_measurement(
            result, node_index=row.node_index,
            generation_ordinal=row.generation_ordinal,
            normalized_value=row.normalized_value,
            delivery_probability=probability, model=model,
        )
    return result


def joint_posterior_moments(
    posterior: JointReceiverPosterior,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(posterior, JointReceiverPosterior):
        raise TypeError("posterior must use JointReceiverPosterior")
    collapsed = _collapse(posterior.components)
    return collapsed.mean.copy(), collapsed.covariance.copy(), collapsed.latest_generation.copy()


def joint_dynamic_marginal(
    posterior: JointReceiverPosterior, current_values: np.ndarray,
    node_index: int, model: IntelEventModel, delivery_probability: float,
) -> float:
    values = np.asarray(current_values, dtype=np.float64)
    if values.shape != (posterior.node_count,):
        raise ValueError("joint marginal current-value roster changed")
    return float(sum(
        row.mass * dynamic_receiver_marginal(
            row.mean, row.covariance, values, node_index, model,
            delivery_probability,
        )
        for row in posterior.components
    ))


def joint_expected_age(
    posterior: JointReceiverPosterior, node_index: int, current_ordinal: int,
) -> float:
    if (
        not isinstance(posterior, JointReceiverPosterior)
        or type(node_index) is not int
        or not 0 <= node_index < posterior.node_count
        or type(current_ordinal) is not int
        or current_ordinal < 0
    ):
        raise ValueError("joint expected-age input is invalid")
    return float(sum(
        row.mass * max(current_ordinal - row.latest_generation[node_index], 1.0)
        for row in posterior.components
    ))


def joint_posterior_sha256(posterior: JointReceiverPosterior) -> str:
    if not isinstance(posterior, JointReceiverPosterior):
        raise TypeError("posterior must use JointReceiverPosterior")
    document = [{
        "mass": row.mass,
        "mean": row.mean.tolist(),
        "covariance": row.covariance.tolist(),
        "latest_generation": row.latest_generation.tolist(),
    } for row in posterior.components]
    raw = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


__all__ = [
    "JointGaussianComponent", "JointReceiptObservation", "JointReceiverPosterior",
    "POSTERIOR_RECEIPT_MODES", "condition_joint_on_measurement",
    "condition_joint_on_receipt_round", "initial_joint_receiver_posterior",
    "joint_dynamic_marginal", "joint_expected_age", "joint_posterior_moments",
    "joint_posterior_sha256", "predict_joint_receiver_posterior",
]

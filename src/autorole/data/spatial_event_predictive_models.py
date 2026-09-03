"""Bounded causal position/velocity beliefs for the Freiburg event task."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Literal

import numpy as np

from autorole.data.spatial_event_network import (
    MomentSummary,
    TopKSummary,
    merge_moments,
    merge_topk,
    quantized_coordinates,
)


BeliefKind = Literal[
    "position_only",
    "alpha_beta",
    "kalman_nearest",
    "kalman_expected_capture",
    "kalman_information_gain",
]
BELIEF_KINDS: tuple[BeliefKind, ...] = (
    "position_only",
    "alpha_beta",
    "kalman_nearest",
    "kalman_expected_capture",
    "kalman_information_gain",
)


def _sha(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class PredictiveBeliefSpec:
    kind: BeliefKind
    alpha: float = 1.0
    beta: float = 0.0
    process_variance_over_sigma2: float = 0.01
    observation_variance_over_sigma2: float = 0.1
    information_gain_weight: float = 0.0
    minimum_summary_weight: int = 0
    minimum_contributors: int = 1
    reset_after_rejected_cuts: int = 1

    def __post_init__(self) -> None:
        values = (
            self.alpha,
            self.beta,
            self.process_variance_over_sigma2,
            self.observation_variance_over_sigma2,
            self.information_gain_weight,
        )
        if (
            self.kind not in BELIEF_KINDS
            or not all(np.isfinite(value) for value in values)
            or not 0.0 <= self.alpha <= 1.0
            or not 0.0 <= self.beta <= 1.0
            or self.process_variance_over_sigma2 <= 0.0
            or self.observation_variance_over_sigma2 <= 0.0
            or self.information_gain_weight < 0.0
            or type(self.minimum_summary_weight) is not int
            or self.minimum_summary_weight < 0
            or type(self.minimum_contributors) is not int
            or self.minimum_contributors < 1
            or type(self.reset_after_rejected_cuts) is not int
            or self.reset_after_rejected_cuts < 1
        ):
            raise ValueError("predictive belief specification is invalid")
        if self.kind != "alpha_beta" and (self.alpha != 1.0 or self.beta != 0.0):
            raise ValueError("alpha and beta are inert outside the alpha-beta belief")
        if self.kind != "kalman_information_gain" and self.information_gain_weight != 0.0:
            raise ValueError("information weight is inert outside information-gain selection")

    @property
    def model_sha256(self) -> str:
        return _sha(self.as_dict())

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "alpha": self.alpha,
            "beta": self.beta,
            "process_variance_over_sigma2": self.process_variance_over_sigma2,
            "observation_variance_over_sigma2": self.observation_variance_over_sigma2,
            "information_gain_weight": self.information_gain_weight,
            "minimum_summary_weight": self.minimum_summary_weight,
            "minimum_contributors": self.minimum_contributors,
            "reset_after_rejected_cuts": self.reset_after_rejected_cuts,
        }


def _transition(delta: float) -> np.ndarray:
    return np.asarray([
        [1.0, 0.0, delta, 0.0],
        [0.0, 1.0, 0.0, delta],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def _process_covariance(delta: float, variance: float) -> np.ndarray:
    d2, d3, d4 = delta**2, delta**3, delta**4
    return variance * np.asarray([
        [d4 / 4.0, 0.0, d3 / 2.0, 0.0],
        [0.0, d4 / 4.0, 0.0, d3 / 2.0],
        [d3 / 2.0, 0.0, d2, 0.0],
        [0.0, d3 / 2.0, 0.0, d2],
    ])


def _stable_topk(score: np.ndarray, k: int) -> tuple[int, ...]:
    values = np.asarray(score, dtype=np.float64)
    if values.ndim != 1 or len(values) <= k or not np.all(np.isfinite(values)):
        raise ValueError("predictive ranking must be a finite strict-subset score")
    return tuple(int(node) for node in np.argsort(-values, kind="stable")[:k])


class MomentBeliefSelector:
    """Trusted causal decoder over one delivered tree moment at each cadence cut."""

    def __init__(
        self,
        spec: PredictiveBeliefSpec,
        coords_xy: np.ndarray,
        *,
        k: int,
        fallback: tuple[int, ...],
        cadence: int,
        sigma_m: float,
        trigger_code: int,
    ) -> None:
        coords = np.asarray(coords_xy, dtype=np.float64)
        if (
            coords.ndim != 2
            or coords.shape[1] != 2
            or not np.all(np.isfinite(coords))
            or len(np.unique(coords, axis=0)) != len(coords)
            or not 1 <= k < len(coords)
            or len(fallback) != k
            or len(set(fallback)) != k
            or any(not 0 <= node < len(coords) for node in fallback)
            or type(cadence) is not int
            or cadence < 1
            or not np.isfinite(sigma_m)
            or sigma_m <= 0.0
            or type(trigger_code) is not int
            or not 0 <= trigger_code <= 254
        ):
            raise ValueError("predictive selector geometry, budget, cadence, or scale changed")
        self.spec = spec
        self.coords = coords.copy()
        self.k = k
        self.fallback = tuple(fallback)
        self.cadence = cadence
        self.sigma_m = float(sigma_m)
        self.trigger_code = trigger_code
        self._qcoords = quantized_coordinates(coords)
        self._state: np.ndarray | None = None
        self._covariance: np.ndarray | None = None
        self._last_position: np.ndarray | None = None
        self._velocity = np.zeros(2, dtype=np.float64)
        self._rejected_cuts = 0
        self.trace: list[dict[str, Any]] = []

    def _moment_measurement(
        self, summary: MomentSummary, qcoords: np.ndarray,
    ) -> tuple[np.ndarray | None, int, int]:
        if not np.array_equal(qcoords, self._qcoords):
            raise ValueError("predictive moment coordinates changed at the decoder")
        if (
            not summary.has_evidence
            or summary.weight < self.spec.minimum_summary_weight
            or summary.contributors < self.spec.minimum_contributors
        ):
            return None, summary.weight, summary.contributors
        center_q = np.asarray(
            (summary.weighted_x / summary.weight, summary.weighted_y / summary.weight),
            dtype=np.float64,
        )
        low, span = np.min(self.coords, axis=0), np.ptp(self.coords, axis=0)
        return low + span * center_q / 255.0, summary.weight, summary.contributors

    def _topk_measurement(
        self, summary: TopKSummary,
    ) -> tuple[np.ndarray | None, int, int]:
        entries = tuple(
            (int(node), int(score)) for node, score in summary.entries
            if int(score) > self.trigger_code
        )
        if any(not 0 <= node < len(self.coords) for node, _ in entries):
            raise ValueError("predictive top-k summary contains an invalid node")
        weights = np.asarray(
            [score - self.trigger_code for _, score in entries], dtype=np.float64
        )
        total = int(np.sum(weights))
        contributors = len(entries)
        if (
            not entries
            or total < self.spec.minimum_summary_weight
            or contributors < self.spec.minimum_contributors
        ):
            return None, total, contributors
        nodes = np.asarray([node for node, _ in entries], dtype=np.int64)
        return np.average(self.coords[nodes], axis=0, weights=weights), total, contributors

    def _reject_or_accept(self, measurement: np.ndarray | None) -> np.ndarray | None:
        if measurement is not None:
            self._rejected_cuts = 0
            return measurement
        self._rejected_cuts += 1
        if self._rejected_cuts >= self.spec.reset_after_rejected_cuts:
            self._state = None
            self._covariance = None
            self._last_position = None
            self._velocity = np.zeros(2, dtype=np.float64)
        return None

    def _alpha_beta_update(self, measurement: np.ndarray | None) -> None:
        if self._state is None:
            if measurement is not None:
                self._state = np.r_[measurement, np.zeros(2)]
            return
        prediction = self._state[:2] + self._state[2:] * self.cadence
        if measurement is None:
            self._state[:2] = prediction
            return
        residual = measurement - prediction
        self._state[:2] = prediction + self.spec.alpha * residual
        self._state[2:] += self.spec.beta * residual / self.cadence

    def _kalman_update(self, measurement: np.ndarray | None, contributors: int) -> None:
        q = self.spec.process_variance_over_sigma2 * self.sigma_m**2
        r = self.spec.observation_variance_over_sigma2 * self.sigma_m**2
        if self._state is None:
            if measurement is None:
                return
            self._state = np.r_[measurement, np.zeros(2)]
            self._covariance = np.diag((r, r, q, q))
            return
        assert self._covariance is not None
        transition = _transition(float(self.cadence))
        self._state = transition @ self._state
        self._covariance = (
            transition @ self._covariance @ transition.T
            + _process_covariance(float(self.cadence), q)
        )
        if measurement is None:
            return
        observation = np.asarray([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ])
        noise = np.eye(2) * r / max(int(contributors), 1)
        innovation_covariance = observation @ self._covariance @ observation.T + noise
        gain = self._covariance @ observation.T @ np.linalg.inv(innovation_covariance)
        self._state = self._state + gain @ (measurement - observation @ self._state)
        identity = np.eye(4)
        residual = identity - gain @ observation
        self._covariance = (
            residual @ self._covariance @ residual.T + gain @ noise @ gain.T
        )

    def _expected_capture(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._state is not None and self._covariance is not None
        score = np.zeros(len(self.coords), dtype=np.float64)
        means = []
        covariances = []
        q = self.spec.process_variance_over_sigma2 * self.sigma_m**2
        sigma2 = self.sigma_m**2
        for horizon in range(1, self.cadence + 1):
            transition = _transition(float(horizon))
            mean = (transition @ self._state)[:2]
            covariance = (
                transition @ self._covariance @ transition.T
                + _process_covariance(float(horizon), q)
            )[:2, :2]
            spread = covariance + np.eye(2) * sigma2
            inverse = np.linalg.inv(spread)
            delta = self.coords - mean
            exponent = np.einsum("ni,ij,nj->n", delta, inverse, delta)
            scale = sigma2 / np.sqrt(max(float(np.linalg.det(spread)), 1.0e-18))
            score += scale * np.exp(-0.5 * exponent)
            means.append(mean)
            covariances.append(covariance)
        return score / self.cadence, np.asarray(means), np.asarray(covariances)

    def _information_selection(
        self, capture: np.ndarray, means: np.ndarray, covariances: np.ndarray,
    ) -> tuple[int, ...]:
        middle = self.cadence // 2
        mean = means[middle]
        covariance = covariances[middle] + np.eye(2) * 1.0e-9
        precision = np.linalg.inv(covariance)
        delta = self.coords - mean
        response = np.exp(-0.5 * np.sum(np.square(delta / self.sigma_m), axis=1))
        gradient = response[:, None] * delta / self.sigma_m**2
        selected: list[int] = []
        for _ in range(self.k):
            gains = np.full(len(self.coords), -np.inf)
            before = np.linalg.slogdet(precision)[1]
            for node in range(len(self.coords)):
                if node not in selected:
                    candidate = precision + np.outer(gradient[node], gradient[node])
                    gains[node] = np.linalg.slogdet(candidate)[1] - before
            finite = np.isfinite(gains)
            gain_scale = max(float(np.max(gains[finite])), 1.0e-12)
            capture_scale = max(float(np.max(capture)), 1.0e-12)
            objective = capture / capture_scale + self.spec.information_gain_weight * gains / gain_scale
            objective[~finite] = -np.inf
            chosen = int(np.argmax(objective))
            selected.append(chosen)
            precision += np.outer(gradient[chosen], gradient[chosen])
        return tuple(selected)

    def _select(
        self, measurement: np.ndarray | None, *, weight: int, contributors: int,
    ) -> tuple[int, ...]:
        measurement = self._reject_or_accept(measurement)
        if self.spec.kind == "position_only":
            if measurement is None:
                selected, prediction, covariance_trace = self.fallback, None, None
            else:
                selected = _stable_topk(
                    -np.linalg.norm(self.coords - measurement, axis=1), self.k
                )
                prediction, covariance_trace = measurement, None
        elif self.spec.kind == "alpha_beta":
            self._alpha_beta_update(measurement)
            if self._state is None:
                selected, prediction, covariance_trace = self.fallback, None, None
            else:
                prediction = self._state[:2] + self._state[2:] * (self.cadence + 1.0) / 2.0
                selected = _stable_topk(
                    -np.linalg.norm(self.coords - prediction, axis=1), self.k
                )
                covariance_trace = None
        else:
            self._kalman_update(measurement, contributors)
            if self._state is None:
                selected, prediction, covariance_trace = self.fallback, None, None
            else:
                capture, means, covariances = self._expected_capture()
                prediction = means[(self.cadence - 1) // 2]
                covariance_trace = float(np.trace(covariances[(self.cadence - 1) // 2]))
                if self.spec.kind == "kalman_nearest":
                    selected = _stable_topk(
                        -np.linalg.norm(self.coords - prediction, axis=1), self.k
                    )
                elif self.spec.kind == "kalman_expected_capture":
                    selected = _stable_topk(capture, self.k)
                else:
                    selected = self._information_selection(capture, means, covariances)
        self.trace.append({
            "measurement_available": measurement is not None,
            "measurement_xy": None if measurement is None else measurement.tolist(),
            "prediction_xy": None if prediction is None else prediction.tolist(),
            "position_covariance_trace": covariance_trace,
            "summary_weight": int(weight),
            "contributors": int(contributors),
            "consecutive_rejected_cuts": self._rejected_cuts,
            "selected": list(selected),
        })
        return selected

    def select_from_moment(
        self, summary: MomentSummary, qcoords: np.ndarray,
    ) -> tuple[int, ...]:
        measurement, weight, contributors = self._moment_measurement(summary, qcoords)
        return self._select(measurement, weight=weight, contributors=contributors)

    def select_from_topk(self, summary: TopKSummary) -> tuple[int, ...]:
        measurement, weight, contributors = self._topk_measurement(summary)
        return self._select(measurement, weight=weight, contributors=contributors)


def moment_summary_from_codes(
    codes: np.ndarray, coords_xy: np.ndarray, *, trigger_code: int,
) -> MomentSummary:
    row = np.asarray(codes)
    coords = np.asarray(coords_xy, dtype=np.float64)
    if row.shape != (len(coords),) or row.dtype != np.uint8:
        raise ValueError("moment summary codes changed")
    qcoords = quantized_coordinates(coords)
    local = []
    for node, code_value in enumerate(row):
        code = None if int(code_value) == 255 else int(code_value)
        local.append(merge_moments(
            code, tuple(int(value) for value in qcoords[node]), (),
            trigger_code=trigger_code,
        ))
    return MomentSummary(
        sum(value.weight for value in local),
        sum(value.weighted_x for value in local),
        sum(value.weighted_y for value in local),
        sum(value.contributors for value in local),
    )


def topk_summary_from_codes(
    codes: np.ndarray, *, trigger_code: int, k: int,
) -> TopKSummary:
    row = np.asarray(codes)
    if (
        row.ndim != 1
        or row.dtype != np.uint8
        or type(k) is not int
        or not 1 <= k < len(row)
    ):
        raise ValueError("top-k summary codes or budget changed")
    children = tuple(
        merge_topk(
            node,
            None if int(code) == 255 else int(code),
            (),
            trigger_code=trigger_code,
            k=k,
        )
        for node, code in enumerate(row)
    )
    return merge_topk(-1, None, children, trigger_code=trigger_code, k=k)


def simulate_predictive_actions(
    codes: np.ndarray,
    coords_xy: np.ndarray,
    *,
    k: int,
    fallback: tuple[int, ...],
    cadence: int,
    sigma_m: float,
    trigger_code: int,
    spec: PredictiveBeliefSpec,
    codec: Literal["moment", "exact_topk"] = "moment",
) -> tuple[tuple[tuple[int, ...], ...], tuple[dict[str, Any], ...]]:
    matrix = np.asarray(codes)
    if matrix.ndim != 2 or matrix.dtype != np.uint8 or len(matrix) < 2:
        raise ValueError("predictive action simulation requires a uint8 time-node matrix")
    if codec not in ("moment", "exact_topk"):
        raise ValueError("unknown predictive codec")
    selector = MomentBeliefSelector(
        spec, coords_xy, k=k, fallback=fallback, cadence=cadence, sigma_m=sigma_m,
        trigger_code=trigger_code,
    )
    qcoords = quantized_coordinates(coords_xy)
    held = fallback
    actions = []
    for step in range(len(matrix) - 1):
        if step % cadence == 0:
            if codec == "moment":
                held = selector.select_from_moment(
                    moment_summary_from_codes(
                        matrix[step], coords_xy, trigger_code=trigger_code
                    ),
                    qcoords,
                )
            else:
                held = selector.select_from_topk(topk_summary_from_codes(
                    matrix[step], trigger_code=trigger_code, k=k,
                ))
        actions.append(held)
    return tuple(actions), tuple(selector.trace)


__all__ = [
    "BELIEF_KINDS",
    "MomentBeliefSelector",
    "PredictiveBeliefSpec",
    "moment_summary_from_codes",
    "simulate_predictive_actions",
    "topk_summary_from_codes",
]

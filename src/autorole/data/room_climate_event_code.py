"""Causal one-byte event codes and selector families for Room Climate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_reporting import ReportingDynamics
from autorole.data.room_climate_reporting_models import (
    RidgeLogistic,
    evenly_spaced_indices,
    fit_grouped_ridge_logistic,
)
from autorole.data.room_climate_timing_content import (
    SparseReportTrace,
    local_evidence_probabilities,
    policy_independent_local_features,
    sparse_trace_from_reports,
)


DEFAULT_CONFIG = Path("configs/tasks/room_climate_event_code_selector_factorial.yaml")
MAXIMUM_NODES = 4
FAMILIES = (
    "all_report_event_code",
    "periodic_event_code",
    "fit_priority_event_code",
    "page_event_code",
    "innovation_event_code",
    "page_or_innovation_event_code",
    "state_change_age_event_code",
    "transition_hazard_event_code",
)


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_event_code_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError("Room Climate event-code config is not a mapping")
    expected = {
        "schema": "autorole.room_climate_event_code_selector_factorial",
        "schema_version": 1,
        "id": "room_climate_event_code_selector_factorial_v1",
    }
    if any(value.get(key) != item for key, item in expected.items()):
        raise ValueError("Room Climate event-code config identity changed")
    expected_split = {
        "model_fit": {"location": "A", "measurement_ids": "1-30"},
        "mechanism_select": {"location": "A", "measurement_ids": "31-40"},
        "validation": {"location": "A", "measurement_ids": "41-60"},
        "development_transfer": {"location": "B", "measurement_ids": "1-44"},
        "held_evaluation": {
            "location": "C",
            "measurement_ids": "1-40",
            "opened": False,
        },
        "reset_unit": "complete_measurement_file",
    }
    if value.get("split") != expected_split:
        raise ValueError("Room Climate event-code split changed")
    if value.get("source", {}).get("held_location_C_opened") is not False:
        raise ValueError("Room Climate held location C was opened")
    budget = value.get("budget", {})
    if (
        budget.get("report_rate_ceilings") != [0.1, 0.16, 0.25]
        or float(budget.get("token_bucket_capacity_reports", -1.0)) != 4.0
        or int(budget.get("payload_bytes_per_report", -1)) != 1
        or budget.get("reporter_switches_are_diagnostic_not_work") is not True
    ):
        raise ValueError("Room Climate event-code budget changed")
    mechanisms = value.get("mechanisms", {})
    if mechanisms.get("static_controls") != [
        "periodic_event_code",
        "fit_priority_event_code",
    ] or mechanisms.get("adaptive_families") != [
        "page_event_code",
        "innovation_event_code",
        "page_or_innovation_event_code",
        "state_change_age_event_code",
        "transition_hazard_event_code",
    ]:
        raise ValueError("Room Climate event-code mechanism roster changed")
    return value


@dataclass(frozen=True)
class EventCodeBasis:
    item: RoomClimateMeasurement
    wire_code: np.ndarray
    payload_values: np.ndarray
    page_score: np.ndarray
    innovation_score: np.ndarray
    hazard_score: np.ndarray
    state: np.ndarray

    def __post_init__(self) -> None:
        rows = len(self.item.event_id)
        arrays = (self.page_score, self.innovation_score, self.hazard_score, self.state)
        if (
            self.wire_code.shape != (rows,)
            or self.wire_code.dtype != np.uint8
            or self.payload_values.shape != (rows, 2)
            or any(value.shape != (rows,) for value in arrays)
            or not np.isfinite(self.payload_values).all()
            or any(not np.isfinite(value).all() for value in arrays)
            or not np.all(np.isin(self.payload_values[:, 0], (-1.0, 1.0)))
            or not np.all(np.isin(self.payload_values[:, 1], (-1.0, 0.0, 1.0)))
        ):
            raise ValueError("Room Climate event-code basis is invalid")
        decoded = np.asarray([decode_event_code(int(value)) for value in self.wire_code])
        if not np.array_equal(decoded, self.payload_values):
            raise ValueError("Room Climate event-code wire bytes do not match payload semantics")


@dataclass(frozen=True)
class EventCodePolicy:
    family: str
    rate: float
    threshold: float = 0.0
    phase: int = 0
    priority_node: int = 1
    refresh_opportunities: int = 8

    def __post_init__(self) -> None:
        if (
            self.family not in FAMILIES
            or self.rate not in (0.1, 0.16, 0.25, 1.0)
            or not np.isfinite(self.threshold)
            or self.phase < 0
            or self.priority_node not in range(1, 5)
            or self.refresh_opportunities < 1
        ):
            raise ValueError("Room Climate event-code policy is invalid")

    @property
    def name(self) -> str:
        return f"{self.family}__rate_{self.rate:.2f}"

    def manifest(self) -> dict:
        return {
            "family": self.family,
            "rate": self.rate,
            "threshold": self.threshold,
            "phase": self.phase,
            "priority_node": self.priority_node,
            "refresh_opportunities": self.refresh_opportunities,
        }


def transition_recovery_target(
    item: RoomClimateMeasurement, horizon_seconds: float
) -> np.ndarray:
    labels = item.occupancy.astype(bool)
    result = np.zeros(len(labels), dtype=np.int8)
    last_transition_ms: int | None = None
    for row, now in enumerate(item.absolute_time_ms):
        if row and labels[row] != labels[row - 1]:
            last_transition_ms = int(now)
        if (
            last_transition_ms is not None
            and int(now) - last_transition_ms <= horizon_seconds * 1000.0
        ):
            result[row] = 1
    return result


def encode_event_code(state: float, direction: float) -> int:
    if state not in (-1.0, 1.0) or direction not in (-1.0, 0.0, 1.0):
        raise ValueError("Room Climate event-code symbol is invalid")
    direction_code = {-1.0: 0, 0.0: 1, 1.0: 2}[direction]
    return int((state > 0.0) | (direction_code << 1))


def decode_event_code(value: int) -> tuple[float, float]:
    if value < 0 or value > 5 or value & 0b11000000:
        raise ValueError("Room Climate event-code byte is invalid")
    direction_code = (value >> 1) & 0b11
    if direction_code > 2:
        raise ValueError("Room Climate event-code direction bits are invalid")
    return (1.0 if value & 1 else -1.0, (-1.0, 0.0, 1.0)[direction_code])


def _hazard_fit_indices(
    target: np.ndarray, maximum: int, negative_ratio: int
) -> np.ndarray:
    positive = np.flatnonzero(target)
    negative = np.flatnonzero(~target.astype(bool))
    if len(positive):
        positive_limit = min(len(positive), max(1, maximum // (negative_ratio + 1)))
        positive = positive[evenly_spaced_indices(len(positive), positive_limit)]
        negative_limit = min(len(negative), maximum - len(positive), negative_ratio * len(positive))
    else:
        negative_limit = min(len(negative), maximum // 4)
    negative = negative[evenly_spaced_indices(len(negative), max(1, negative_limit))]
    return np.sort(np.concatenate((positive, negative)))


def fit_transition_hazard(
    measurements: Sequence[RoomClimateMeasurement],
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
) -> RidgeLogistic:
    features = []
    labels = []
    groups = []
    model = config["model"]
    maximum = int(model["maximum_fit_rows_per_measurement"])
    ratio = int(config["mechanisms"]["transition_hazard"]["negative_to_positive_sampling_ratio"])
    horizon = float(config["evaluation"]["transition_horizon_seconds"])
    for group, item in enumerate(measurements):
        local = policy_independent_local_features(item, dynamics, config)
        target = transition_recovery_target(item, horizon)
        chosen = _hazard_fit_indices(target, maximum, ratio)
        features.append(local[chosen])
        labels.append(target[chosen])
        groups.append(np.full(len(chosen), group, dtype=np.int64))
    combined_labels = np.concatenate(labels)
    if len(np.unique(combined_labels)) != 2:
        raise ValueError("Room Climate transition-hazard fit has only one class")
    return fit_grouped_ridge_logistic(
        np.concatenate(features),
        combined_labels,
        np.concatenate(groups),
        ridge=float(model["transition_hazard_ridge"]),
        maximum_iterations=int(model["maximum_iterations"]),
        tolerance=float(model["convergence_tolerance"]),
    )


def build_event_code_basis(
    item: RoomClimateMeasurement,
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
    local_model: RidgeLogistic,
    hazard_model: RidgeLogistic,
) -> EventCodeBasis:
    local = policy_independent_local_features(item, dynamics, config)
    clip = tuple(float(value) for value in config["model"]["probability_clip"])
    probability = local_evidence_probabilities(item, dynamics, config, local_model)
    logits = np.log(probability / (1.0 - probability))
    state = np.where(probability >= 0.5, 1.0, -1.0)
    direction = np.zeros(len(logits), dtype=np.float64)
    innovation = np.zeros(len(logits), dtype=np.float64)
    previous = np.zeros(MAXIMUM_NODES, dtype=np.float64)
    initialized = np.zeros(MAXIMUM_NODES, dtype=bool)
    for row, source_node in enumerate(item.node_id):
        node = int(source_node) - 1
        if initialized[node]:
            delta = float(logits[row] - previous[node])
            direction[row] = float(np.sign(delta))
            innovation[row] = abs(delta)
        previous[node] = logits[row]
        initialized[node] = True
    payload = np.column_stack((state, direction))
    wire = np.asarray(
        [encode_event_code(float(left), float(right)) for left, right in payload],
        dtype=np.uint8,
    )
    return EventCodeBasis(
        item,
        wire,
        payload,
        local[:, 4],
        innovation,
        hazard_model.predict(local, clip),
        state,
    )


def hybrid_scales(
    bases: Sequence[EventCodeBasis], quantile: float
) -> tuple[float, float]:
    if not 0.0 < quantile < 1.0:
        raise ValueError("Room Climate hybrid scale quantile is invalid")
    page = max(float(np.quantile(np.concatenate([row.page_score for row in bases]), quantile)), 1e-8)
    innovation = max(
        float(np.quantile(np.concatenate([row.innovation_score for row in bases]), quantile)),
        1e-8,
    )
    return page, innovation


def policy_scores(
    basis: EventCodeBasis,
    family: str,
    scales: tuple[float, float],
) -> np.ndarray:
    if family == "page_event_code":
        return basis.page_score
    if family == "innovation_event_code":
        return basis.innovation_score
    if family == "page_or_innovation_event_code":
        return np.maximum(basis.page_score / scales[0], basis.innovation_score / scales[1])
    if family == "transition_hazard_event_code":
        return basis.hazard_score
    raise ValueError("Room Climate event-code family has no policy-independent score")


def rollout_event_code_policy(
    basis: EventCodeBasis,
    policy: EventCodePolicy,
    config: Mapping[str, object],
    scales: tuple[float, float],
) -> SparseReportTrace:
    item = basis.item
    capacity = float(config["budget"]["token_bucket_capacity_reports"])
    tokens = np.zeros(MAXIMUM_NODES, dtype=np.float64)
    global_tokens = 0.0
    opportunities = np.zeros(MAXIMUM_NODES, dtype=np.int64)
    last_reported_state = np.zeros(MAXIMUM_NODES, dtype=np.float64)
    report_initialized = np.zeros(MAXIMUM_NODES, dtype=bool)
    report_age = np.zeros(MAXIMUM_NODES, dtype=np.int64)
    reports = np.zeros(len(item.event_id), dtype=bool)
    scores = np.zeros(len(item.event_id), dtype=np.float64)
    independent = None
    if policy.family in {
        "page_event_code",
        "innovation_event_code",
        "page_or_innovation_event_code",
        "transition_hazard_event_code",
    }:
        independent = policy_scores(basis, policy.family, scales)
    interval = max(1, int(round(1.0 / policy.rate)))
    for row, source_node in enumerate(item.node_id):
        node = int(source_node) - 1
        tokens[node] = min(capacity, tokens[node] + policy.rate)
        global_tokens = min(capacity, global_tokens + policy.rate)
        eligible = tokens[node] + 1e-12 >= 1.0
        if policy.family == "all_report_event_code":
            report = True
            score = 1.0
        elif policy.family == "periodic_event_code":
            score = float((int(opportunities[node]) - policy.phase) % interval == 0)
            report = eligible and bool(score)
        elif policy.family == "fit_priority_event_code":
            score = float(int(source_node) == policy.priority_node)
            report = bool(score) and global_tokens + 1e-12 >= 1.0
        elif policy.family == "state_change_age_event_code":
            changed = report_initialized[node] and basis.state[row] != last_reported_state[node]
            due = report_age[node] >= policy.refresh_opportunities
            score = float(changed) + report_age[node] / policy.refresh_opportunities
            report = eligible and (changed or due or not report_initialized[node])
        else:
            assert independent is not None
            score = float(independent[row])
            report = eligible and score >= policy.threshold
        scores[row] = score
        if report:
            reports[row] = True
            if policy.family == "fit_priority_event_code":
                global_tokens -= 1.0
            elif policy.family != "all_report_event_code":
                tokens[node] -= 1.0
            last_reported_state[node] = basis.state[row]
            report_initialized[node] = True
            report_age[node] = 0
        else:
            report_age[node] += 1
        opportunities[node] += 1
    return sparse_trace_from_reports(
        item,
        reports=reports,
        selector_scores=scores,
        payload_values=basis.payload_values,
        payload_bytes_per_report=int(config["budget"]["payload_bytes_per_report"]),
    )


__all__ = [
    "DEFAULT_CONFIG",
    "EventCodeBasis",
    "EventCodePolicy",
    "build_event_code_basis",
    "decode_event_code",
    "encode_event_code",
    "fit_transition_hazard",
    "hybrid_scales",
    "load_event_code_config",
    "policy_scores",
    "rollout_event_code_policy",
    "transition_recovery_target",
]

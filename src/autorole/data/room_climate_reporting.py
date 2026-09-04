"""Causal native-row reporting semantics for the Room Climate source."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_reporting_models import (
    FeatureNormalizer,
    RidgeLogistic,
    RidgeValueModel,
    fit_normalizer,
)


DEFAULT_CONFIG = Path("configs/tasks/room_climate_native_reporting_matrix.yaml")
MAXIMUM_NODES = 4
SINK_FEATURES = 14
LOCAL_FEATURES = 11


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_reporting_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError("Room Climate reporting config is not a mapping")
    expected = {
        "schema": "autorole.room_climate_native_reporting_matrix",
        "schema_version": 1,
        "id": "room_climate_native_reporting_matrix_v1",
        "parent": "room_climate_native_event_boundary_v1",
    }
    if any(value.get(key) != item for key, item in expected.items()):
        raise ValueError("Room Climate reporting config identity changed")
    split = value.get("split", {})
    if (
        split.get("model_fit") != {"location": "A", "measurement_ids": "1-30"}
        or split.get("mechanism_select")
        != {"location": "A", "measurement_ids": "31-40"}
        or split.get("validation") != {"location": "A", "measurement_ids": "41-60"}
        or split.get("development_transfer")
        != {"location": "B", "measurement_ids": "1-44"}
        or split.get("held_evaluation", {}).get("opened") is not False
    ):
        raise ValueError("Room Climate reporting split changed")
    budget = value.get("budget", {})
    if (
        float(budget.get("maximum_report_fraction_per_node", -1)) != 0.25
        or float(budget.get("token_bucket_capacity_reports", -1)) != 4.0
        or float(budget.get("token_accrual_per_native_node_opportunity", -1)) != 0.25
        or int(budget.get("payload_bytes_per_report", -1)) != 4
    ):
        raise ValueError("Room Climate reporting budget changed")
    if value.get("source", {}).get("held_location_C_opened") is not False:
        raise ValueError("Room Climate held location C was opened")
    return value


@dataclass(frozen=True)
class ReportingDynamics:
    normalizer: FeatureNormalizer
    ar_coefficient: np.ndarray
    process_variance: np.ndarray
    page_drift: float

    def manifest(self) -> dict:
        return {
            "normalizer": self.normalizer.manifest(),
            "ar_coefficient": self.ar_coefficient.tolist(),
            "process_variance": self.process_variance.tolist(),
            "page_drift": self.page_drift,
        }


def fit_reporting_dynamics(
    measurements: Sequence[RoomClimateMeasurement], *, minimum_variance: float
) -> ReportingDynamics:
    if not measurements or any(item.location != "A" for item in measurements):
        raise ValueError("Room Climate dynamics require location-A fit measurements")
    normalizer = fit_normalizer(np.concatenate([item.climate for item in measurements]))
    previous = []
    current = []
    differences = []
    for item in measurements:
        standardized = normalizer.transform(item.climate)
        for node in sorted(map(int, np.unique(item.node_id))):
            values = standardized[item.node_id == node]
            previous.append(values[:-1])
            current.append(values[1:])
            differences.append(np.linalg.norm(values[1:] - values[:-1], axis=1))
    before = np.concatenate(previous)
    after = np.concatenate(current)
    denominator = np.sum(np.square(before), axis=0) + 1.0e-8
    phi = np.clip(np.sum(before * after, axis=0) / denominator, 0.0, 0.999)
    residual = after - before * phi
    variance = np.maximum(np.mean(np.square(residual), axis=0), minimum_variance)
    drift = float(np.quantile(np.concatenate(differences), 0.5))
    for array in (phi, variance):
        array.setflags(write=False)
    return ReportingDynamics(normalizer, phi, variance, drift)


@dataclass(frozen=True)
class ReportingPolicy:
    name: str
    threshold: float = 0.0
    phase: int = 0
    priority_order: tuple[int, ...] = (1, 2, 3, 4)

    def __post_init__(self) -> None:
        allowed = {
            "all_report",
            "no_report",
            "fit_best_priority_node",
            "periodic_per_node",
            "reset_fast_page_innovation",
            "unreset_page_state_ablation",
            "state_space_information_gain",
            "direct_fit_value_reporter",
            "outcome_aware_myopic_oracle",
        }
        if self.name not in allowed or not np.isfinite(self.threshold):
            raise ValueError("Room Climate reporting policy is invalid")
        if sorted(self.priority_order) != [1, 2, 3, 4] or self.phase not in range(4):
            raise ValueError("Room Climate static policy parameters are invalid")

    def manifest(self) -> dict:
        return {
            "name": self.name,
            "threshold": self.threshold,
            "phase": self.phase,
            "priority_order": list(self.priority_order),
        }


@dataclass(frozen=True)
class ReportingTrace:
    case_id: str
    location: str
    measurement_id: int
    sink_features: np.ndarray
    labels: np.ndarray
    native_node_id: np.ndarray
    absolute_time_ms: np.ndarray
    reports: np.ndarray
    selector_scores: np.ndarray
    local_features: np.ndarray
    counterfactual_before: np.ndarray | None
    counterfactual_after: np.ndarray | None
    report_count: int
    payload_bytes: int
    reporter_switches: int

    def __post_init__(self) -> None:
        rows = len(self.labels)
        if (
            self.sink_features.shape != (rows, SINK_FEATURES)
            or self.native_node_id.shape != (rows,)
            or self.absolute_time_ms.shape != (rows,)
            or self.reports.shape != (rows,)
            or self.selector_scores.shape != (rows,)
            or self.local_features.shape != (rows, LOCAL_FEATURES)
            or self.report_count != int(np.count_nonzero(self.reports))
            or self.payload_bytes != 4 * self.report_count
            or not np.isfinite(self.sink_features).all()
            or not np.isfinite(self.local_features).all()
        ):
            raise ValueError("Room Climate reporting trace is inconsistent")


class _CausalState:
    def __init__(self, carry: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        self.cache = np.zeros((MAXIMUM_NODES, 2), dtype=np.float64)
        self.cache_time = np.zeros(MAXIMUM_NODES, dtype=np.int64)
        self.initialized = np.zeros(MAXIMUM_NODES, dtype=bool)
        self.last_delivered = np.zeros(2, dtype=np.float64)
        self.last_delivered_node = 0
        self.local_previous = np.zeros((MAXIMUM_NODES, 2), dtype=np.float64)
        self.local_initialized = np.zeros(MAXIMUM_NODES, dtype=bool)
        self.last_report = np.zeros((MAXIMUM_NODES, 2), dtype=np.float64)
        self.report_initialized = np.zeros(MAXIMUM_NODES, dtype=bool)
        self.report_age = np.zeros(MAXIMUM_NODES, dtype=np.int64)
        self.tokens = np.zeros(MAXIMUM_NODES, dtype=np.float64)
        self.opportunities = np.zeros(MAXIMUM_NODES, dtype=np.int64)
        self.global_token = 0.0
        if carry is None:
            self.ewma = np.zeros((MAXIMUM_NODES, 2), dtype=np.float64)
            self.page = np.zeros(MAXIMUM_NODES, dtype=np.float64)
        else:
            self.ewma, self.page = (np.array(value, copy=True) for value in carry)

    def page_carry(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array(self.ewma, copy=True), np.array(self.page, copy=True)


def _sink_features(
    state: _CausalState,
    now_ms: int,
    roster_size: int,
    override: tuple[int, np.ndarray] | None = None,
) -> np.ndarray:
    cache = np.array(state.cache, copy=True)
    initialized = np.array(state.initialized, copy=True)
    times = np.array(state.cache_time, copy=True)
    last = state.last_delivered
    last_node = state.last_delivered_node
    if override is not None:
        node, values = override
        cache[node] = values
        initialized[node] = True
        times[node] = now_ms
        last = values
        last_node = node + 1
    chosen = cache[initialized]
    if len(chosen):
        summaries = np.concatenate(
            (chosen.mean(axis=0), chosen.std(axis=0), chosen.min(axis=0), chosen.max(axis=0))
        )
        ages = np.log1p(np.maximum(0.0, (now_ms - times[initialized]) / 1000.0))
        age_summary = np.array([ages.mean(), ages.max()])
    else:
        summaries = np.zeros(8, dtype=np.float64)
        age_summary = np.zeros(2, dtype=np.float64)
    result = np.concatenate(
        (
            summaries,
            np.array([np.count_nonzero(initialized) / roster_size]),
            age_summary,
            last,
            np.array([last_node / MAXIMUM_NODES]),
        )
    )
    if result.shape != (SINK_FEATURES,):
        raise RuntimeError("Room Climate sink feature contract changed")
    return result


def _local_context(
    state: _CausalState,
    node: int,
    current: np.ndarray,
    dynamics: ReportingDynamics,
    *,
    page_ewma: float,
    page_persistence: float,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    previous = state.local_previous[node] if state.local_initialized[node] else current
    prediction = dynamics.ar_coefficient * previous
    standardized_residual = (current - prediction) / np.sqrt(dynamics.process_variance)
    state_score = float(np.linalg.norm(standardized_residual))
    ewma = state.ewma[node] if state.local_initialized[node] else current
    innovation = float(np.linalg.norm(current - ewma))
    page = max(
        0.0,
        page_persistence * float(state.page[node]) + innovation - dynamics.page_drift,
    )
    last_report = state.last_report[node] if state.report_initialized[node] else np.zeros(2)
    local = np.concatenate(
        (
            current,
            np.abs(current - previous),
            np.abs(current - last_report),
            np.array(
                [
                    np.log1p(state.report_age[node]),
                    page,
                    state_score,
                    state.tokens[node],
                    float(state.report_initialized[node]),
                ]
            ),
        )
    )
    if local.shape != (LOCAL_FEATURES,):
        raise RuntimeError("Room Climate local feature contract changed")
    next_ewma = (1.0 - page_ewma) * ewma + page_ewma * current
    return local, page, state_score, next_ewma


def rollout_reporting_policy(
    item: RoomClimateMeasurement,
    policy: ReportingPolicy,
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
    *,
    direct_model: RidgeValueModel | None = None,
    oracle_decoder: RidgeLogistic | None = None,
    oracle_clip: tuple[float, float] = (1.0e-6, 0.999999),
    page_carry: tuple[np.ndarray, np.ndarray] | None = None,
    climate_override: np.ndarray | None = None,
    capture_counterfactual: bool = False,
) -> tuple[ReportingTrace, tuple[np.ndarray, np.ndarray]]:
    climate = item.climate if climate_override is None else np.asarray(climate_override)
    if climate.shape != item.climate.shape or not np.isfinite(climate).all():
        raise ValueError("Room Climate transformed values are invalid")
    values = dynamics.normalizer.transform(climate)
    labels = item.occupancy.astype(np.int8)
    mechanism = config["mechanisms"]
    page_config = mechanism["page"]
    budget = config["budget"]
    rate = float(budget["token_accrual_per_native_node_opportunity"])
    capacity = float(budget["token_bucket_capacity_reports"])
    page_ewma = float(page_config["ewma"])
    page_persistence = float(page_config["persistence"])
    unreset = policy.name == "unreset_page_state_ablation"
    state = _CausalState(page_carry if unreset else None)
    rows = len(item.event_id)
    features = np.empty((rows, SINK_FEATURES), dtype=np.float64)
    local_features = np.empty((rows, LOCAL_FEATURES), dtype=np.float64)
    scores = np.zeros(rows, dtype=np.float64)
    reports = np.zeros(rows, dtype=bool)
    before_rows = np.empty_like(features) if capture_counterfactual else None
    after_rows = np.empty_like(features) if capture_counterfactual else None
    roster = tuple(sorted(map(int, np.unique(item.node_id))))
    priority = next(node for node in policy.priority_order if node in roster)
    previous_report_node = 0
    switches = 0

    for row in range(rows):
        source_node = int(item.node_id[row])
        node = source_node - 1
        now = int(item.absolute_time_ms[row])
        current = values[row]
        state.tokens[node] = min(capacity, state.tokens[node] + rate)
        state.global_token = min(capacity, state.global_token + rate)
        local, page, state_score, next_ewma = _local_context(
            state,
            node,
            current,
            dynamics,
            page_ewma=page_ewma,
            page_persistence=page_persistence,
        )
        before = _sink_features(state, now, len(roster))
        after = _sink_features(state, now, len(roster), override=(node, current))
        local_features[row] = local
        if before_rows is not None and after_rows is not None:
            before_rows[row], after_rows[row] = before, after

        eligible = state.tokens[node] + 1.0e-12 >= 1.0
        score = 0.0
        if policy.name == "all_report":
            report = True
        elif policy.name == "no_report":
            report = False
        elif policy.name == "fit_best_priority_node":
            score = float(source_node == priority)
            report = (
                source_node == priority and state.global_token + 1.0e-12 >= 1.0
            )
        elif policy.name == "periodic_per_node":
            report = eligible and (int(state.opportunities[node]) + policy.phase) % 4 == 3
        elif policy.name in {"reset_fast_page_innovation", "unreset_page_state_ablation"}:
            score = page
            report = eligible and score >= policy.threshold
        elif policy.name == "state_space_information_gain":
            report_age = float(state.report_age[node])
            score = state_score * np.sqrt(1.0 + report_age / 4.0)
            report = eligible and score >= policy.threshold
        elif policy.name == "direct_fit_value_reporter":
            if direct_model is None:
                raise ValueError("Room Climate direct policy requires its fit-only model")
            score = float(direct_model.predict(local[None, :])[0])
            report = eligible and score >= policy.threshold
        else:
            if oracle_decoder is None:
                raise ValueError("Room Climate oracle requires the frozen shared decoder")
            target = float(labels[row])
            probabilities = oracle_decoder.predict(np.stack((before, after)), oracle_clip)
            improvement = (probabilities[0] - target) ** 2 - (probabilities[1] - target) ** 2
            score = float(improvement)
            report = eligible and score > 0.0
        scores[row] = score
        if report:
            reports[row] = True
            if policy.name == "fit_best_priority_node":
                state.global_token -= 1.0
            elif policy.name not in {"all_report"}:
                state.tokens[node] -= 1.0
            state.cache[node] = current
            state.cache_time[node] = now
            state.initialized[node] = True
            state.last_delivered = np.array(current, copy=True)
            state.last_delivered_node = source_node
            state.last_report[node] = current
            state.report_initialized[node] = True
            state.report_age[node] = 0
            if previous_report_node and previous_report_node != source_node:
                switches += 1
            previous_report_node = source_node
        else:
            state.report_age[node] += 1
        features[row] = after if report else before
        state.local_previous[node] = current
        state.local_initialized[node] = True
        state.ewma[node] = next_ewma
        state.page[node] = page
        state.opportunities[node] += 1

    trace = ReportingTrace(
        f"{item.location}_{item.measurement_id:02d}",
        item.location,
        item.measurement_id,
        features,
        labels,
        item.node_id,
        item.absolute_time_ms,
        reports,
        scores,
        local_features,
        before_rows,
        after_rows,
        int(np.count_nonzero(reports)),
        int(np.count_nonzero(reports)) * int(budget["payload_bytes_per_report"]),
        switches,
    )
    return trace, state.page_carry()


def rollout_policy_set(
    measurements: Sequence[RoomClimateMeasurement],
    policy: ReportingPolicy,
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
    **kwargs: object,
) -> tuple[ReportingTrace, ...]:
    traces = []
    carry = None
    for item in measurements:
        trace, carry = rollout_reporting_policy(
            item, policy, dynamics, config, page_carry=carry, **kwargs
        )
        traces.append(trace)
    return tuple(traces)


__all__ = [
    "DEFAULT_CONFIG",
    "LOCAL_FEATURES",
    "ReportingDynamics",
    "ReportingPolicy",
    "ReportingTrace",
    "fit_reporting_dynamics",
    "load_reporting_config",
    "rollout_policy_set",
    "rollout_reporting_policy",
]

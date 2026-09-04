"""Causal timing/content views for sparse Room Climate reports.

Only received report events update the sink state.  The evaluator may query the
held prediction at each native timestamp, but suppressed source identity and
payload values are deliberately absent from the sink feature construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.room_climate import LOCATION_NODES, RoomClimateMeasurement
from autorole.data.room_climate_reporting import ReportingDynamics
from autorole.data.room_climate_reporting_models import RidgeLogistic


DEFAULT_CONFIG = Path("configs/tasks/room_climate_reporting_timing_content_factorial.yaml")
MAXIMUM_NODES = 4
PAYLOAD_CHANNELS = 2


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_timing_content_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError("Room Climate timing/content config is not a mapping")
    expected = {
        "schema": "autorole.room_climate_reporting_timing_content_factorial",
        "schema_version": 1,
        "id": "room_climate_reporting_timing_content_factorial_v1",
    }
    if any(value.get(key) != item for key, item in expected.items()):
        raise ValueError("Room Climate timing/content config identity changed")
    if value.get("source", {}).get("held_location_C_opened") is not False:
        raise ValueError("Room Climate held location C was opened")
    split = value.get("split", {})
    if split != {
        "model_fit": {"location": "A", "measurement_ids": "1-30"},
        "mechanism_select": {"location": "A", "measurement_ids": "31-40"},
        "validation": {"location": "A", "measurement_ids": "41-60"},
        "development_transfer": {"location": "B", "measurement_ids": "1-44"},
        "held_evaluation": {"location": "C", "measurement_ids": "1-40", "opened": False},
    }:
        raise ValueError("Room Climate timing/content split changed")
    budget = value.get("budget", {})
    if (
        float(budget.get("maximum_report_fraction_per_node", -1.0)) != 0.25
        or float(budget.get("token_bucket_capacity_reports", -1.0)) != 4.0
        or float(budget.get("token_accrual_per_native_node_opportunity", -1.0)) != 0.25
        or int(budget.get("comparison_payload_bytes", -1)) != 4
    ):
        raise ValueError("Room Climate timing/content budget changed")
    modes = value.get("factorial", {}).get("sink_views")
    if modes != ["timing_only", "content_state_only", "timing_and_content"]:
        raise ValueError("Room Climate timing/content sink views changed")
    families = value.get("mechanisms", {}).get("parallel_local_families")
    if families != ["reset_page", "local_logit_innovation", "local_logit_confidence"]:
        raise ValueError("Room Climate timing/content mechanism roster changed")
    return value


@dataclass(frozen=True)
class SparseReportTrace:
    case_id: str
    location: str
    measurement_id: int
    labels: np.ndarray
    native_node_id: np.ndarray
    absolute_time_ms: np.ndarray
    reports: np.ndarray
    selector_scores: np.ndarray
    payload_values: np.ndarray
    report_count: int
    payload_bytes: int
    reporter_switches: int

    def __post_init__(self) -> None:
        rows = len(self.labels)
        if (
            self.native_node_id.shape != (rows,)
            or self.absolute_time_ms.shape != (rows,)
            or self.reports.shape != (rows,)
            or self.selector_scores.shape != (rows,)
            or self.payload_values.shape != (rows, PAYLOAD_CHANNELS)
            or self.report_count != int(np.count_nonzero(self.reports))
            or self.payload_bytes < self.report_count
            or not np.isfinite(self.selector_scores).all()
            or not np.isfinite(self.payload_values).all()
            or np.any(self.payload_values[~self.reports] != 0.0)
        ):
            raise ValueError("Room Climate sparse report trace is inconsistent")


@dataclass(frozen=True)
class EventFeatureTrace:
    case_id: str
    location: str
    measurement_id: int
    sink_features: np.ndarray
    labels: np.ndarray
    native_node_id: np.ndarray
    absolute_time_ms: np.ndarray
    reports: np.ndarray
    report_count: int
    payload_bytes: int
    reporter_switches: int

    def __post_init__(self) -> None:
        rows = len(self.labels)
        if (
            self.sink_features.ndim != 2
            or self.sink_features.shape[0] != rows
            or self.sink_features.shape[1] < 1
            or self.native_node_id.shape != (rows,)
            or self.absolute_time_ms.shape != (rows,)
            or self.reports.shape != (rows,)
            or self.report_count != int(np.count_nonzero(self.reports))
            or not np.isfinite(self.sink_features).all()
        ):
            raise ValueError("Room Climate event feature trace is inconsistent")


def policy_independent_local_features(
    item: RoomClimateMeasurement, dynamics: ReportingDynamics, config: Mapping[str, object]
) -> np.ndarray:
    """Return current-node features whose state never depends on report actions."""
    values = dynamics.normalizer.transform(item.climate)
    previous = np.zeros((MAXIMUM_NODES, 2), dtype=np.float64)
    initialized = np.zeros(MAXIMUM_NODES, dtype=bool)
    ewma = np.zeros((MAXIMUM_NODES, 2), dtype=np.float64)
    page = np.zeros(MAXIMUM_NODES, dtype=np.float64)
    page_config = config["mechanisms"]["page"]
    alpha = float(page_config["ewma"])
    persistence = float(page_config["persistence"])
    result = np.empty((len(values), 6), dtype=np.float64)
    for row, source_node in enumerate(item.node_id):
        node = int(source_node) - 1
        current = values[row]
        prior = previous[node] if initialized[node] else current
        prediction = dynamics.ar_coefficient * prior
        state_score = float(
            np.linalg.norm((current - prediction) / np.sqrt(dynamics.process_variance))
        )
        center = ewma[node] if initialized[node] else current
        innovation = float(np.linalg.norm(current - center))
        page_value = max(
            0.0, persistence * float(page[node]) + innovation - dynamics.page_drift
        )
        result[row] = np.concatenate(
            (current, np.abs(current - prior), np.array([page_value, state_score]))
        )
        previous[node] = current
        ewma[node] = (1.0 - alpha) * center + alpha * current
        page[node] = page_value
        initialized[node] = True
    if not np.isfinite(result).all():
        raise RuntimeError("Room Climate local evidence features are nonfinite")
    return result


def local_evidence_probabilities(
    item: RoomClimateMeasurement,
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
    model: RidgeLogistic,
) -> np.ndarray:
    clip = tuple(float(value) for value in config["model"]["probability_clip"])
    return model.predict(policy_independent_local_features(item, dynamics, config), clip)


def sparse_trace_from_reports(
    item: RoomClimateMeasurement,
    *,
    reports: np.ndarray,
    selector_scores: np.ndarray,
    payload_values: np.ndarray,
    payload_bytes_per_report: int,
) -> SparseReportTrace:
    reports = np.asarray(reports, dtype=bool)
    selector_scores = np.asarray(selector_scores, dtype=np.float64)
    payload_values = np.asarray(payload_values, dtype=np.float64)
    masked = np.zeros((len(reports), PAYLOAD_CHANNELS), dtype=np.float64)
    masked[reports] = payload_values[reports]
    prior = 0
    switches = 0
    for source_node in item.node_id[reports]:
        current = int(source_node)
        if prior and prior != current:
            switches += 1
        prior = current
    count = int(np.count_nonzero(reports))
    return SparseReportTrace(
        f"{item.location}_{item.measurement_id:02d}",
        item.location,
        item.measurement_id,
        item.occupancy.astype(np.int8),
        item.node_id,
        item.absolute_time_ms,
        reports,
        selector_scores,
        masked,
        count,
        count * int(payload_bytes_per_report),
        switches,
    )


def rollout_local_evidence_policy(
    item: RoomClimateMeasurement,
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
    model: RidgeLogistic,
    *,
    family: str,
    threshold: float,
) -> SparseReportTrace:
    if family not in {"local_logit_innovation", "local_logit_confidence"}:
        raise ValueError("unknown Room Climate local evidence policy")
    probabilities = local_evidence_probabilities(item, dynamics, config, model)
    logits = np.log(probabilities / (1.0 - probabilities))
    previous = np.zeros(MAXIMUM_NODES, dtype=np.float64)
    initialized = np.zeros(MAXIMUM_NODES, dtype=bool)
    tokens = np.zeros(MAXIMUM_NODES, dtype=np.float64)
    reports = np.zeros(len(probabilities), dtype=bool)
    scores = np.zeros(len(probabilities), dtype=np.float64)
    budget = config["budget"]
    rate = float(budget["token_accrual_per_native_node_opportunity"])
    capacity = float(budget["token_bucket_capacity_reports"])
    for row, source_node in enumerate(item.node_id):
        node = int(source_node) - 1
        tokens[node] = min(capacity, tokens[node] + rate)
        if family == "local_logit_innovation":
            prior = previous[node] if initialized[node] else logits[row]
            score = abs(float(logits[row] - prior))
        else:
            score = abs(float(logits[row]))
        eligible = tokens[node] + 1.0e-12 >= 1.0
        reports[row] = eligible and score >= threshold
        scores[row] = score
        if reports[row]:
            tokens[node] -= 1.0
        previous[node] = logits[row]
        initialized[node] = True
    payload = np.column_stack((logits, np.zeros(len(logits), dtype=np.float64)))
    return sparse_trace_from_reports(
        item,
        reports=reports,
        selector_scores=scores,
        payload_values=payload,
        payload_bytes_per_report=int(budget["comparison_payload_bytes"]),
    )


def _permuted_payloads(trace: SparseReportTrace) -> np.ndarray:
    result = np.array(trace.payload_values, copy=True)
    for source_node in LOCATION_NODES[trace.location]:
        chosen = np.flatnonzero(trace.reports & (trace.native_node_id == source_node))
        result[chosen] = result[chosen[::-1]]
    return result


def build_event_feature_trace(
    trace: SparseReportTrace,
    view: str,
    *,
    reverse_payload_within_node: bool = False,
) -> EventFeatureTrace:
    if view not in {"timing_only", "content_state_only", "timing_and_content"}:
        raise ValueError("unknown Room Climate sink event view")
    payloads = _permuted_payloads(trace) if reverse_payload_within_node else trace.payload_values
    cache = np.zeros((MAXIMUM_NODES, PAYLOAD_CHANNELS), dtype=np.float64)
    cache_time = np.zeros(MAXIMUM_NODES, dtype=np.int64)
    initialized = np.zeros(MAXIMUM_NODES, dtype=bool)
    last_node = 0
    rows = []
    for row, now in enumerate(trace.absolute_time_ms):
        current_report = np.zeros(MAXIMUM_NODES, dtype=np.float64)
        if trace.reports[row]:
            node = int(trace.native_node_id[row]) - 1
            cache[node] = payloads[row]
            cache_time[node] = int(now)
            initialized[node] = True
            current_report[node] = 1.0
            last_node = node + 1
        age = np.zeros(MAXIMUM_NODES, dtype=np.float64)
        age[initialized] = np.log1p(
            np.maximum(0.0, (int(now) - cache_time[initialized]) / 1000.0)
        )
        last = np.zeros(MAXIMUM_NODES, dtype=np.float64)
        if last_node:
            last[last_node - 1] = 1.0
        timing = np.concatenate((age, initialized.astype(np.float64), current_report, last))
        content = np.concatenate((cache.reshape(-1), initialized.astype(np.float64)))
        if view == "timing_only":
            feature = timing
        elif view == "content_state_only":
            feature = content
        else:
            feature = np.concatenate((cache.reshape(-1), timing))
        rows.append(feature)
    return EventFeatureTrace(
        trace.case_id,
        trace.location,
        trace.measurement_id,
        np.asarray(rows),
        trace.labels,
        trace.native_node_id,
        trace.absolute_time_ms,
        trace.reports,
        trace.report_count,
        trace.payload_bytes,
        trace.reporter_switches,
    )


def build_event_feature_set(
    traces: Sequence[SparseReportTrace],
    view: str,
    *,
    reverse_payload_within_node: bool = False,
) -> tuple[EventFeatureTrace, ...]:
    return tuple(
        build_event_feature_trace(
            trace, view, reverse_payload_within_node=reverse_payload_within_node
        )
        for trace in traces
    )


__all__ = [
    "DEFAULT_CONFIG",
    "EventFeatureTrace",
    "SparseReportTrace",
    "build_event_feature_set",
    "build_event_feature_trace",
    "load_timing_content_config",
    "local_evidence_probabilities",
    "policy_independent_local_features",
    "rollout_local_evidence_policy",
    "sparse_trace_from_reports",
]

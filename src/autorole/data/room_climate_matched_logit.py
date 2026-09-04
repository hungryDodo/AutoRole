"""Matched local-logit payload schedules for Room Climate reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_reporting import (
    ReportingDynamics,
    ReportingPolicy,
    rollout_policy_set,
)
from autorole.data.room_climate_reporting_models import RidgeLogistic
from autorole.data.room_climate_timing_content import (
    SparseReportTrace,
    local_evidence_probabilities,
    rollout_local_evidence_policy,
    sparse_trace_from_reports,
)


DEFAULT_CONFIG = Path("configs/tasks/room_climate_matched_logit_selector_matrix.yaml")


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_matched_logit_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError("Room Climate matched-logit config is not a mapping")
    expected = {
        "schema": "autorole.room_climate_matched_logit_selector_matrix",
        "schema_version": 1,
        "id": "room_climate_matched_logit_selector_matrix_v1",
    }
    if any(value.get(key) != item for key, item in expected.items()):
        raise ValueError("Room Climate matched-logit config identity changed")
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
        raise ValueError("Room Climate matched-logit split changed")
    budget = value.get("budget", {})
    if (
        float(budget.get("maximum_report_fraction_per_node", -1.0)) != 0.25
        or float(budget.get("token_bucket_capacity_reports", -1.0)) != 4.0
        or float(budget.get("token_accrual_per_native_node_opportunity", -1.0)) != 0.25
        or int(budget.get("comparison_payload_bytes", -1)) != 4
        or budget.get("reporter_switches_are_diagnostic_not_work") is not True
    ):
        raise ValueError("Room Climate matched-logit budget changed")
    expected_arms = [
        "all_report_logit",
        "fit_priority_logit",
        "periodic_logit",
        "page_logit",
        "local_logit_confidence",
        "local_logit_innovation",
    ]
    if value.get("mechanisms", {}).get("matched_payload_arms") != expected_arms:
        raise ValueError("Room Climate matched-logit arm roster changed")
    return value


def selected_parent_threshold(parent: Mapping[str, object], family: str) -> float:
    rows = parent["fit_and_selection"][family]["selection_rows"]
    candidates = [
        (
            float(row["selection_macro_average_precision"]),
            -float(row["selection_report_fraction"]),
            -float(row["threshold"]),
            float(row["threshold"]),
        )
        for row in rows
    ]
    if not candidates:
        raise ValueError("Room Climate parent local-logit selection is empty")
    return max(candidates)[3]


def local_logit_payloads(
    item: RoomClimateMeasurement,
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
    local_model: RidgeLogistic,
) -> np.ndarray:
    probabilities = local_evidence_probabilities(item, dynamics, config, local_model)
    logits = np.log(probabilities / (1.0 - probabilities))
    result = np.column_stack((logits, np.zeros(len(logits), dtype=np.float64)))
    if not np.isfinite(result).all():
        raise RuntimeError("Room Climate local-logit payload is nonfinite")
    return result


def sparse_logit_from_reporting_policy(
    measurements: Sequence[RoomClimateMeasurement],
    policy: ReportingPolicy,
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
    reporting_config: Mapping[str, object],
    local_model: RidgeLogistic,
) -> tuple[SparseReportTrace, ...]:
    scheduled = rollout_policy_set(measurements, policy, dynamics, reporting_config)
    payload_bytes = int(config["budget"]["comparison_payload_bytes"])
    return tuple(
        sparse_trace_from_reports(
            item,
            reports=trace.reports,
            selector_scores=trace.selector_scores,
            payload_values=local_logit_payloads(item, dynamics, config, local_model),
            payload_bytes_per_report=payload_bytes,
        )
        for item, trace in zip(measurements, scheduled, strict=True)
    )


def sparse_logit_from_local_policy(
    measurements: Sequence[RoomClimateMeasurement],
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
    local_model: RidgeLogistic,
    *,
    family: str,
    threshold: float,
) -> tuple[SparseReportTrace, ...]:
    return tuple(
        rollout_local_evidence_policy(
            item,
            dynamics,
            config,
            local_model,
            family=family,
            threshold=threshold,
        )
        for item in measurements
    )


__all__ = [
    "DEFAULT_CONFIG",
    "load_matched_logit_config",
    "local_logit_payloads",
    "selected_parent_threshold",
    "sparse_logit_from_local_policy",
    "sparse_logit_from_reporting_policy",
]

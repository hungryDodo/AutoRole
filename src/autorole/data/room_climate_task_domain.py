"""Causal task-window and decoder-domain audit for Room Climate.

The module replays frozen one-byte report traces.  Occupancy labels are used only
to define fit/evaluation membership and metrics; they never affect reports or
sink features.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_event_code_evaluation import SPLITS
from autorole.data.room_climate_reporting_metrics import average_precision, balanced_accuracy
from autorole.data.room_climate_reporting_models import (
    RidgeLogistic,
    evenly_spaced_indices,
    fit_grouped_ridge_logistic,
)
from autorole.data.room_climate_residual_burst import (
    ResidualPolicy,
    build_residual_history_trace,
    rollout_residual_policy,
)
from autorole.data.room_climate_residual_burst_evaluation import _build_bases
from autorole.data.room_climate_timing_content import EventFeatureTrace


DEFAULT_CONFIG = Path("configs/tasks/room_climate_task_domain_audit.yaml")
WINDOWS = (0, 60, 180)
MECHANISMS = (
    ("signed_delta_int4x2", "periodic"),
    ("signed_delta_int4x2", "stateless_innovation"),
    ("signed_delta_int4x2", "persistent_burst_30s"),
    ("signed_ewma_residual_int4x2", "periodic"),
    ("signed_ewma_residual_int4x2", "persistent_burst_30s"),
)


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_task_domain_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError("Room Climate task/domain config is not a mapping")
    expected = {
        "schema": "autorole.room_climate_task_domain_audit",
        "schema_version": 1,
        "id": "room_climate_task_domain_audit_v1",
    }
    if any(value.get(key) != item for key, item in expected.items()):
        raise ValueError("Room Climate task/domain identity changed")
    split = value.get("split", {})
    if split != {
        "A_model_fit": {"location": "A", "measurement_ids": "1-30"},
        "A_threshold_select": {"location": "A", "measurement_ids": "31-40"},
        "A_validation": {"location": "A", "measurement_ids": "41-60"},
        "B_cross_location_all": {"location": "B", "measurement_ids": "1-44"},
        "B_local_model_fit": {"location": "B", "measurement_ids": "1-24"},
        "B_local_threshold_select": {"location": "B", "measurement_ids": "25-32"},
        "B_local_evaluation": {"location": "B", "measurement_ids": "33-44"},
        "held_evaluation": {
            "location": "C",
            "measurement_ids": "1-40",
            "opened": False,
        },
        "reset_unit": "complete_measurement_file",
    }:
        raise ValueError("Room Climate task/domain split changed")
    fixed = value.get("fixed_trace", {})
    roster = tuple(
        (str(row.get("representation")), str(row.get("schedule")))
        for row in fixed.get("mechanisms", ())
    )
    if (
        float(fixed.get("report_rate", -1.0)) != 0.16
        or int(fixed.get("payload_bytes_per_report", -1)) != 1
        or roster != MECHANISMS
    ):
        raise ValueError("Room Climate task/domain trace roster changed")
    if tuple(value.get("task_boundary", {}).get("stable_trailing_window_seconds", ())) != WINDOWS:
        raise ValueError("Room Climate task/domain window roster changed")
    limits = value.get("limits", {})
    if (
        int(limits.get("expected_mechanisms", -1)) != len(MECHANISMS)
        or int(limits.get("expected_windows", -1)) != len(WINDOWS)
        or int(limits.get("maximum_decoder_fits", -1)) != 30
        or limits.get("no_location_C_access") is not True
        or value.get("source", {}).get("held_location_C_opened") is not False
    ):
        raise ValueError("Room Climate task/domain safety boundary changed")
    model = value.get("model", {})
    if model != {
        "probability_clip": [1.0e-6, 0.999999],
        "threshold_grid": [0.1, 0.8, 0.02],
        "maximum_fit_rows_per_measurement": 1024,
        "ridge": 0.01,
        "maximum_iterations": 30,
        "convergence_tolerance": 1.0e-7,
    }:
        raise ValueError("Room Climate task/domain model changed")
    expected_primary = (
        "signed_ewma_residual_int4x2__persistent_burst_30s__rate_0.16"
    )
    expected_secondary = "signed_delta_int4x2__persistent_burst_30s__rate_0.16"
    diagnostic = value.get("diagnostic_thresholds", {})
    if (
        diagnostic.get("primary_mechanism") != expected_primary
        or diagnostic.get("secondary_post_outcome_diagnostic") != expected_secondary
        or float(diagnostic.get("material_absolute_macro_ap_difference", -1.0)) != 0.05
        or diagnostic.get("no_mechanism_selection_from_this_consumed_AB_diagnostic")
        is not True
    ):
        raise ValueError("Room Climate task/domain diagnostic rule changed")
    return value


def stable_trailing_mask(trace: EventFeatureTrace, window_seconds: int) -> np.ndarray:
    """Select rows whose complete causal trailing interval has one label."""
    if window_seconds not in WINDOWS:
        raise ValueError("Room Climate task/domain window is not frozen")
    labels = np.asarray(trace.labels, dtype=np.int8)
    times = np.asarray(trace.absolute_time_ms, dtype=np.int64)
    if len(labels) < 1 or np.any(times[1:] < times[:-1]):
        raise ValueError("Room Climate task/domain trace order changed")
    if window_seconds == 0:
        return np.ones(len(labels), dtype=bool)
    duration_ms = int(window_seconds * 1000)
    stable_since = int(times[0])
    result = np.zeros(len(labels), dtype=bool)
    for row in range(1, len(labels)):
        if labels[row] != labels[row - 1]:
            stable_since = int(times[row])
        result[row] = int(times[row]) - stable_since >= duration_ms
    return result


def _masked_rows(
    traces: Sequence[EventFeatureTrace], window_seconds: int, maximum: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = []
    labels = []
    groups = []
    for group, trace in enumerate(traces):
        eligible = np.flatnonzero(stable_trailing_mask(trace, window_seconds))
        if not len(eligible):
            raise ValueError("Room Climate task/domain fit has no eligible row")
        chosen = eligible[evenly_spaced_indices(len(eligible), min(len(eligible), maximum))]
        features.append(trace.sink_features[chosen])
        labels.append(trace.labels[chosen])
        groups.append(np.full(len(chosen), group, dtype=np.int64))
    return np.concatenate(features), np.concatenate(labels), np.concatenate(groups)


def _fit_decoder(
    traces: Sequence[EventFeatureTrace], window_seconds: int, config: Mapping[str, object]
) -> RidgeLogistic:
    model = config["model"]
    features, labels, groups = _masked_rows(
        traces, window_seconds, int(model["maximum_fit_rows_per_measurement"])
    )
    return fit_grouped_ridge_logistic(
        features,
        labels,
        groups,
        ridge=float(model["ridge"]),
        maximum_iterations=int(model["maximum_iterations"]),
        tolerance=float(model["convergence_tolerance"]),
    )


def _select_threshold(
    decoder: RidgeLogistic,
    traces: Sequence[EventFeatureTrace],
    window_seconds: int,
    config: Mapping[str, object],
) -> tuple[float, float]:
    clip = tuple(float(value) for value in config["model"]["probability_clip"])
    low, high, step = (float(value) for value in config["model"]["threshold_grid"])
    rows = []
    for threshold in np.arange(low, high + step / 2.0, step):
        scores = []
        for trace in traces:
            mask = stable_trailing_mask(trace, window_seconds)
            labels = trace.labels[mask]
            if len(np.unique(labels)) != 2:
                raise ValueError("Room Climate task/domain selection lost a class")
            probabilities = decoder.predict(trace.sink_features[mask], clip)
            scores.append(balanced_accuracy(labels, probabilities, float(threshold)))
        rows.append((float(np.mean(scores)), float(threshold)))
    score, threshold = max(rows, key=lambda row: (row[0], -abs(row[1] - 0.5), -row[1]))
    return threshold, score


def _score(
    decoder: RidgeLogistic,
    threshold: float,
    traces: Sequence[EventFeatureTrace],
    window_seconds: int,
    config: Mapping[str, object],
) -> dict:
    clip = tuple(float(value) for value in config["model"]["probability_clip"])
    per_measurement = []
    pooled_labels = []
    pooled_probabilities = []
    total_rows = sum(len(trace.labels) for trace in traces)
    for trace in traces:
        mask = stable_trailing_mask(trace, window_seconds)
        labels = trace.labels[mask]
        if len(np.unique(labels)) != 2:
            raise ValueError("Room Climate task/domain score lost a class")
        probabilities = decoder.predict(trace.sink_features[mask], clip)
        per_measurement.append(
            {
                "case_id": trace.case_id,
                "source_rows": len(trace.labels),
                "eligible_rows": int(np.count_nonzero(mask)),
                "excluded_rows": int(np.count_nonzero(~mask)),
                "positive_rows": int(np.count_nonzero(labels)),
                "average_precision": average_precision(labels, probabilities),
                "brier": float(np.mean(np.square(probabilities - labels))),
                "balanced_accuracy": balanced_accuracy(labels, probabilities, threshold),
                "reports_full_trace": trace.report_count,
                "payload_bytes_full_trace": trace.payload_bytes,
                "reports_in_eligible_rows": int(np.count_nonzero(trace.reports[mask])),
            }
        )
        pooled_labels.append(labels)
        pooled_probabilities.append(probabilities)
    labels = np.concatenate(pooled_labels)
    probabilities = np.concatenate(pooled_probabilities)
    eligible_rows = len(labels)
    return {
        "measurements": len(traces),
        "source_rows": total_rows,
        "eligible_rows": eligible_rows,
        "excluded_rows": total_rows - eligible_rows,
        "eligible_fraction": eligible_rows / total_rows,
        "positive_rows": int(np.count_nonzero(labels)),
        "measurement_macro_average_precision": float(
            np.mean([row["average_precision"] for row in per_measurement])
        ),
        "pooled_average_precision": average_precision(labels, probabilities),
        "macro_brier": float(np.mean([row["brier"] for row in per_measurement])),
        "macro_balanced_accuracy": float(
            np.mean([row["balanced_accuracy"] for row in per_measurement])
        ),
        "full_trace_work": {
            "source_sensor_reads": total_rows,
            "reports": int(sum(trace.report_count for trace in traces)),
            "payload_bytes": int(sum(trace.payload_bytes for trace in traces)),
            "reporter_switches": int(sum(trace.reporter_switches for trace in traces)),
        },
        "per_measurement": per_measurement,
    }


def _paired_domain_effect(
    a_trained: Mapping[str, object], b_local: Mapping[str, object], seed: int
) -> dict:
    a_rows = a_trained["per_measurement"]
    b_rows = b_local["per_measurement"]
    if [row["case_id"] for row in a_rows] != [row["case_id"] for row in b_rows]:
        raise ValueError("Room Climate task/domain B evaluation roster changed")
    left = np.asarray([row["average_precision"] for row in a_rows], dtype=np.float64)
    right = np.asarray([row["average_precision"] for row in b_rows], dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(left), size=(5000, len(left)))
    differences = right[indices].mean(axis=1) - left[indices].mean(axis=1)
    return {
        "method": "paired_measurement_bootstrap",
        "seed": seed,
        "resamples": 5000,
        "absolute_macro_ap_difference": float(np.mean(right) - np.mean(left)),
        "absolute_difference_interval_95": [
            float(np.quantile(differences, 0.025)),
            float(np.quantile(differences, 0.975)),
        ],
        "measurement_wins": int(np.count_nonzero(right > left)),
        "measurements": len(left),
        "macro_brier_difference": float(b_local["macro_brier"] - a_trained["macro_brier"]),
    }


@dataclass(frozen=True)
class _FittedProtocol:
    decoder: RidgeLogistic
    threshold: float
    selection_balanced_accuracy: float

    def manifest(self) -> dict:
        return {
            "decoder": self.decoder.manifest(),
            "decision_threshold": self.threshold,
            "selection_macro_balanced_accuracy": self.selection_balanced_accuracy,
        }


def _fit_protocol(
    fit: Sequence[EventFeatureTrace],
    select: Sequence[EventFeatureTrace],
    window_seconds: int,
    config: Mapping[str, object],
) -> _FittedProtocol:
    provisional = _fit_decoder(fit, window_seconds, config)
    threshold, balanced = _select_threshold(
        provisional, select, window_seconds, config
    )
    final = _fit_decoder(tuple(fit) + tuple(select), window_seconds, config)
    return _FittedProtocol(final, threshold, balanced)


def run_task_domain_audit(
    measurements: Sequence[RoomClimateMeasurement],
    config: Mapping[str, object],
    parent: Mapping[str, object],
    residual_config: Mapping[str, object],
    event_config: Mapping[str, object],
    reporting_config: Mapping[str, object],
) -> dict:
    expected_parent = (
        "ONE_BYTE_RESIDUAL_BURST_FAILS_STRONG_AB_GATE__REASSESS_TASK_OR_ACQUISITION"
    )
    if parent.get("decision") != expected_parent:
        raise ValueError("Room Climate task/domain parent decision changed")
    bases, _, _, thresholds, _ = _build_bases(
        measurements, residual_config, event_config, reporting_config
    )
    traces = {}
    for representation, schedule in MECHANISMS:
        policy = ResidualPolicy(
            representation,
            schedule,
            0.16,
            0.0 if schedule == "periodic" else thresholds[representation],
            burst_seconds=30.0,
            phase=0,
        )
        traces[policy.name] = {
            split: tuple(
                build_residual_history_trace(
                    rollout_residual_policy(row, policy, residual_config),
                    residual_config,
                )
                for row in bases[representation][split]
            )
            for split in SPLITS
        }
    results = {}
    summary_rows = []
    for arm_index, (arm, by_split) in enumerate(traces.items()):
        b_all = by_split["development_transfer"]
        results[arm] = {}
        for window_index, window in enumerate(WINDOWS):
            a_model = _fit_protocol(
                by_split["model_fit"], by_split["mechanism_select"], window, config
            )
            b_model = _fit_protocol(b_all[:24], b_all[24:32], window, config)
            a_validation = _score(
                a_model.decoder, a_model.threshold, by_split["validation"], window, config
            )
            b_cross_all = _score(
                a_model.decoder, a_model.threshold, b_all, window, config
            )
            b_cross_late = _score(
                a_model.decoder, a_model.threshold, b_all[32:], window, config
            )
            b_local = _score(
                b_model.decoder, b_model.threshold, b_all[32:], window, config
            )
            effect = _paired_domain_effect(
                b_cross_late,
                b_local,
                9044090 + arm_index * len(WINDOWS) + window_index,
            )
            results[arm][str(window)] = {
                "window_seconds": window,
                "A_trained_model": a_model.manifest(),
                "B_local_model": b_model.manifest(),
                "A_validation_A_trained": a_validation,
                "B_all_A_trained": b_cross_all,
                "B33_44_A_trained": b_cross_late,
                "B33_44_B_local": b_local,
                "B33_44_local_minus_cross": effect,
            }
            summary_rows.append(
                {
                    "arm": arm,
                    "window_seconds": window,
                    "reports_A_validation": a_validation["full_trace_work"]["reports"],
                    "reports_B_all": b_cross_all["full_trace_work"]["reports"],
                    "A_validation_macro_ap": a_validation[
                        "measurement_macro_average_precision"
                    ],
                    "B_all_cross_location_macro_ap": b_cross_all[
                        "measurement_macro_average_precision"
                    ],
                    "B33_44_cross_location_macro_ap": b_cross_late[
                        "measurement_macro_average_precision"
                    ],
                    "B33_44_local_fit_macro_ap": b_local[
                        "measurement_macro_average_precision"
                    ],
                    "B33_44_local_minus_cross_macro_ap": effect[
                        "absolute_macro_ap_difference"
                    ],
                    "A_eligible_fraction": a_validation["eligible_fraction"],
                    "B_eligible_fraction": b_cross_all["eligible_fraction"],
                }
            )
    primary = str(config["diagnostic_thresholds"]["primary_mechanism"])
    primary_rows = results[primary]
    cutoff = float(
        config["diagnostic_thresholds"]["material_absolute_macro_ap_difference"]
    )
    task_effect_a = (
        primary_rows["180"]["A_validation_A_trained"][
            "measurement_macro_average_precision"
        ]
        - primary_rows["0"]["A_validation_A_trained"][
            "measurement_macro_average_precision"
        ]
    )
    task_effect_b = (
        primary_rows["180"]["B_all_A_trained"][
            "measurement_macro_average_precision"
        ]
        - primary_rows["0"]["B_all_A_trained"][
            "measurement_macro_average_precision"
        ]
    )
    domain_effect = primary_rows["180"]["B33_44_local_minus_cross"][
        "absolute_macro_ap_difference"
    ]
    task_material = max(task_effect_a, task_effect_b) >= cutoff
    domain_material = domain_effect >= cutoff
    if task_material and domain_material:
        decision = "TASK_TIMING_AND_DECODER_DOMAIN_SHIFT_BOTH_MATERIAL"
    elif task_material:
        decision = "SOURCE_ALIGNED_TASK_BOUNDARY_MATERIAL__CROSS_LOCATION_SHIFT_REMAINS"
    elif domain_material:
        decision = "DECODER_DOMAIN_SHIFT_MATERIAL__TASK_WINDOW_NOT_PRIMARY"
    else:
        decision = "WINDOW_AND_LOCAL_DECODER_DO_NOT_REPAIR__CLOSE_ROOM_CLIMATE_ROUTE"
    return {
        "schema": "autorole.room_climate_task_domain_audit_result.v1",
        "decision": decision,
        "held_location_C_opened": False,
        "mechanisms": list(traces),
        "windows_seconds": list(WINDOWS),
        "decoder_fits": len(traces) * len(WINDOWS) * 2,
        "summary_rows": summary_rows,
        "results": results,
        "root_cause": {
            "primary_mechanism": primary,
            "material_absolute_macro_ap_difference": cutoff,
            "A_zero_to_180_macro_ap_difference": task_effect_a,
            "B_zero_to_180_macro_ap_difference": task_effect_b,
            "B33_44_local_minus_cross_at_180_macro_ap_difference": domain_effect,
            "task_boundary_material": task_material,
            "decoder_domain_shift_material": domain_material,
        },
        "boundaries": {
            "locations_A_B_are_consumed_development_data": True,
            "location_C_values_labels_floorplan_opened": False,
            "all_windows_replay_identical_one_byte_report_traces": True,
            "labels_only_define_fit_and_metric_membership": True,
            "B_local_protocol_is_nonselectable_domain_diagnostic": True,
            "stable_window_sensitivity_is_not_source_paper_reproduction": True,
            "source_paper_participant_day_folds_are_not_available_here": True,
            "no_mechanism_role_simulator_radio_energy_or_hardware_claim": True,
        },
    }


__all__ = [
    "DEFAULT_CONFIG",
    "MECHANISMS",
    "WINDOWS",
    "load_task_domain_config",
    "run_task_domain_audit",
    "stable_trailing_mask",
]

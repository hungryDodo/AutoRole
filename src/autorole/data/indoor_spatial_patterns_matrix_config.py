"""Exact parser for the bounded Indoor Spatial Patterns development matrix."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import yaml

from autorole.data.indoor_spatial_patterns_reporting import (
    EVENT_SELECTORS,
    REFERENCE_SELECTORS,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/indoor_spatial_patterns_development_matrix.yaml"
EXPECTED_VIEWS = {
    "five_minute": {"native_rows_per_bin": 30, "maximum_silence_bins": 24},
    "fifteen_minute": {"native_rows_per_bin": 90, "maximum_silence_bins": 8},
}
REFERENCE_DECODERS = ("diagonal_received", "full_received")
EVENT_DECODERS = ("diagonal_received", "full_received", "full_censored")


def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_development_matrix_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "matrix config")
    if (
        config.get("schema") != "autorole.indoor_spatial_patterns_development_matrix"
        or config.get("schema_version") != 1
        or config.get("id") != "indoor_spatial_patterns_development_matrix_v1"
        or config.get("output_json")
        != "outputs/p1r_indoor/indoor_spatial_patterns_development_matrix_v1.json"
    ):
        raise ValueError("Indoor development matrix identity changed")
    source = _mapping(config.get("source"), "matrix source")
    boundary = ROOT / str(source.get("boundary", ""))
    if (
        source.get("boundary") != "configs/tasks/indoor_spatial_patterns_transfer_boundary.yaml"
        or source.get("boundary_sha256") != sha256_path(boundary)
        or source.get("fit_campaign") != "Sample00"
        or source.get("validation_campaign") != "Sample01"
        or source.get("held_deployment") != ["Sample02", "Sample03", "Sample04", "Sample05"]
        or source.get("held_opened") is not False
        or source.get("excluded") != ["Sample06", "Sample07"]
    ):
        raise ValueError("Indoor development source boundary changed")
    task = _mapping(config.get("task"), "matrix task")
    if (
        task.get("primary_channel") != "temperature_c"
        or int(task.get("node_count", 0)) != 13
        or int(task.get("native_period_seconds", 0)) != 10
        or task.get("all_nodes_sense_every_native_sample") is not True
        or task.get("bin_aggregation")
        != "arithmetic_mean_of_complete_campaign_start_aligned_windows"
        or task.get("decision_cut")
        != "each_node_observes_its_current_local_bin_then_decides_report_or_no_report"
        or task.get("delivery_model") != "reliable_single_collector_task_opportunity_ceiling"
        or task.get("prediction_cut") != "after_same_bin_reports_arrive"
        or task.get("target") != "current_complete_13_node_temperature_field"
        or task.get("views") != EXPECTED_VIEWS
        or task.get("native_ten_second") != "readiness_only_not_in_mechanism_selection"
    ):
        raise ValueError("Indoor development task changed")
    fit = _mapping(config.get("fit"), "matrix fit")
    if (
        fit.get("chronological_fractions")
        != {"model": [0.0, 0.5], "trigger": [0.5, 0.75], "arm_selection": [0.75, 1.0]}
        or float(fit.get("covariance_shrinkage", -1)) != 0.15
        or float(fit.get("minimum_variance", -1)) != 1.0e-8
        or fit.get("no_validation_or_held_parameter_fit") is not True
    ):
        raise ValueError("Indoor development fit split changed")
    matrix = _mapping(config.get("matrix"), "matrix roster")
    if (
        float(matrix.get("target_report_rate", 0)) != 0.2
        or tuple(matrix.get("reference_selectors", ())) != REFERENCE_SELECTORS
        or tuple(matrix.get("gate_reference_selectors", ()))
        != ("periodic_round_robin", "geometry_static")
        or tuple(matrix.get("event_selectors", ())) != EVENT_SELECTORS
        or tuple(matrix.get("reference_decoders", ())) != REFERENCE_DECODERS
        or tuple(matrix.get("event_decoders", ())) != EVENT_DECODERS
        or int(matrix.get("heartbeat_physical_limit_seconds", 0)) != 7200
        or matrix.get("all_decoders_replay_one_frozen_action_trace_per_selector") is not True
        or matrix.get("full_censored_method")
        != "sequential_truncated_gaussian_moment_match"
        or matrix.get("full_censored_is_approximate") is not True
        or matrix.get("information_static_is_development_saturation_diagnostic_not_transfer_gate")
        is not True
        or matrix.get("held_geometry_static_must_be_recomputed_from_published_LAB2_coordinates")
        is not True
    ):
        raise ValueError("Indoor development matrix roster changed")
    selection = _mapping(config.get("selection"), "matrix selection")
    if (
        selection.get("select_one_whole_reference_and_one_whole_event_arm_per_view_on_fit_arm_selection_only")
        is not True
        or selection.get("objective") != "minimum_full_field_mse"
        or selection.get("gate_reference_excludes_LAB1_value_fitted_static_node_ids") is not True
        or selection.get("candidate_must_not_exceed_reference_report_count") is not True
        or selection.get("no_feasible_candidate")
        != "retain_full_matrix_and_fail_gate"
        or selection.get("validation_selects_no_parameter_or_arm") is not True
    ):
        raise ValueError("Indoor development selection rule changed")
    decision = _mapping(config.get("decision"), "matrix decision")
    if (
        float(decision.get("minimum_full_field_gain", -1)) != 0.15
        or float(decision.get("minimum_common_unreported_gain", -1)) != 0.15
        or decision.get("require_positive_paired_interval_lower_bound") is not True
        or decision.get("require_candidate_reports_not_greater") is not True
        or decision.get("require_both_five_and_fifteen_minute_views") is not True
        or decision.get("held_opening_requires_all_checks") is not True
    ):
        raise ValueError("Indoor development decision rule changed")
    limits = _mapping(config.get("limits"), "matrix limits")
    if (
        int(limits.get("maximum_horizons", 0)) != 2
        or int(limits.get("maximum_selectors", 0)) != 6
        or int(limits.get("maximum_decoded_rows_per_phase_and_view", 0)) != 15
        or int(limits.get("numerical_threads", 0)) != 1
        or limits.get("no_open_sweep") is not True
        or limits.get("no_held_access") is not True
    ):
        raise ValueError("Indoor development limits changed")
    return dict(config)


__all__ = [
    "DEFAULT_CONFIG",
    "EVENT_DECODERS",
    "EXPECTED_VIEWS",
    "REFERENCE_DECODERS",
    "load_development_matrix_config",
    "sha256_path",
]

"""Outcome-blind continuity audit for the native Orebro release protocol."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from autorole.data.orebro_3dsen import Orebro3DSENData, OrebroExperiment


SCHEMA = "autorole.orebro-release-semantics-audit.v1"


def _longest_exact_run_seconds(timestamps: np.ndarray, values: np.ndarray) -> float:
    if len(timestamps) != len(values) or len(values) == 0:
        raise ValueError("continuity run inputs must be aligned and nonempty")
    changes = np.flatnonzero(np.diff(values) != 0.0)
    boundaries = np.concatenate((np.asarray([-1]), changes, np.asarray([len(values) - 1])))
    starts = boundaries[:-1] + 1
    ends = boundaries[1:]
    durations = timestamps[ends] - timestamps[starts]
    return float(np.max(durations))


def _segment(experiment: OrebroExperiment, start: float, end: float) -> np.ndarray:
    selected = (experiment.timestamps_s >= start) & (experiment.timestamps_s < end)
    if np.count_nonzero(selected) < 2:
        raise ValueError("Orebro audit segment is incomplete")
    return selected


def audit_experiment(
    experiment: OrebroExperiment,
    *,
    baseline_start_s: float,
    release_start_s: float,
    constant_run_minimum_s: float,
    minimum_flagged_node_fraction: float,
    final_baseline_window_s: float,
    maximum_network_change_rate: float,
    boundary_window_s: float,
    concentration_jump_ppm: float,
) -> dict[str, Any]:
    """Measure pre-release exact-value holds; the quality decision uses no outcome sample."""

    baseline_mask = _segment(experiment, baseline_start_s, release_start_s)
    timestamps = experiment.timestamps_s[baseline_mask]
    concentration = experiment.concentration_ppm[baseline_mask].astype(np.float64)
    if concentration.ndim != 2 or not np.all(np.isfinite(concentration)):
        raise ValueError("Orebro concentration baseline is invalid")
    longest = np.asarray([
        _longest_exact_run_seconds(timestamps, concentration[:, node])
        for node in range(concentration.shape[1])
    ])
    held_nodes = int(np.count_nonzero(longest >= constant_run_minimum_s))
    final_mask = _segment(
        experiment, release_start_s - final_baseline_window_s, release_start_s
    )
    final_values = experiment.concentration_ppm[final_mask].astype(np.float64)
    network_change_rate = float(np.mean(np.diff(final_values, axis=0) != 0.0))
    minimum_nodes = int(np.ceil(minimum_flagged_node_fraction * concentration.shape[1]))
    quality_flag = bool(
        held_nodes >= minimum_nodes and network_change_rate <= maximum_network_change_rate
    )

    midpoint = 0.5 * (baseline_start_s + release_start_s)
    first = experiment.concentration_ppm[
        _segment(experiment, baseline_start_s, midpoint)
    ].astype(np.float64)
    second = experiment.concentration_ppm[
        _segment(experiment, midpoint, release_start_s)
    ].astype(np.float64)
    before = _segment(
        experiment, release_start_s - boundary_window_s, release_start_s
    )
    after = _segment(
        experiment, release_start_s, release_start_s + boundary_window_s
    )
    pre = np.mean(experiment.concentration_ppm[before].astype(np.float64), axis=0)
    post = np.mean(experiment.concentration_ppm[after].astype(np.float64), axis=0)
    jump = post - pre

    def environment_jump(values: np.ndarray) -> float:
        source = values.astype(np.float64)
        left = np.mean(source[before], axis=0)
        right = np.mean(source[after], axis=0)
        return float(np.max(np.abs(right - left)))

    return {
        "experiment_id": int(experiment.condition.experiment_id),
        "partition": experiment.condition.partition,
        "source_strength": experiment.condition.source_strength,
        "artificial_airflow": experiment.condition.artificial_airflow,
        "pre_release_quality_flag": quality_flag,
        "quality_flag_uses_post_release_samples": False,
        "node_count": int(concentration.shape[1]),
        "minimum_nodes_for_flag": minimum_nodes,
        "nodes_with_exact_constant_run_at_least_threshold": held_nodes,
        "node_fraction_with_exact_constant_run_at_least_threshold": float(
            held_nodes / concentration.shape[1]
        ),
        "median_longest_exact_constant_run_s": float(np.median(longest)),
        "maximum_longest_exact_constant_run_s": float(np.max(longest)),
        "network_change_rate_final_baseline_window": network_change_rate,
        "baseline_first_half_mean_ppm": float(np.mean(first)),
        "baseline_second_half_mean_ppm": float(np.mean(second)),
        "baseline_half_mean_shift_ppm": float(np.mean(second) - np.mean(first)),
        "release_boundary_mean_jump_ppm": float(np.mean(jump)),
        "release_boundary_median_jump_ppm": float(np.median(jump)),
        "release_boundary_nodes_above_jump_threshold": int(
            np.count_nonzero(np.abs(jump) > concentration_jump_ppm)
        ),
        "release_boundary_temperature_max_abs_jump_deg_c": environment_jump(
            experiment.temperature_deg_c
        ),
        "release_boundary_humidity_max_abs_jump_percent": environment_jump(
            experiment.humidity_percent
        ),
        "release_boundary_wind_speed_abs_jump_m_s": environment_jump(
            experiment.wind_speed_m_s
        ),
        "longest_exact_constant_run_s_by_node": longest.tolist(),
    }


def run_orebro_release_semantics_audit(
    data: Orebro3DSENData, config: Mapping[str, Any]
) -> dict[str, Any]:
    protocol = config["protocol"]
    rule = config["quality_rule"]
    corroboration = config["corroboration"]
    expected = tuple(
        config["split"]["train_experiments"]
        + config["split"]["consumed_validation_experiments"]
    )
    by_id = {item.condition.experiment_id: item for item in data.experiments}
    if set(by_id) != set(expected) or len(by_id) != len(data.experiments) or set(
        data.unopened_experiment_ids
    ) != {4, 10}:
        raise ValueError("Orebro continuity audit received the wrong experiment boundary")
    ordered_experiments = tuple(by_id[experiment_id] for experiment_id in expected)
    rows = tuple(
        audit_experiment(
            experiment,
            baseline_start_s=float(protocol["baseline_start_s"]),
            release_start_s=float(protocol["release_start_s"]),
            constant_run_minimum_s=float(rule["exact_constant_run_minimum_s"]),
            minimum_flagged_node_fraction=float(rule["minimum_flagged_node_fraction"]),
            final_baseline_window_s=float(rule["final_baseline_window_s"]),
            maximum_network_change_rate=float(rule["maximum_network_change_rate"]),
            boundary_window_s=float(corroboration["boundary_window_s"]),
            concentration_jump_ppm=float(corroboration["concentration_jump_ppm"]),
        )
        for experiment in ordered_experiments
    )
    flagged = [row for row in rows if row["pre_release_quality_flag"]]
    clean = [row for row in rows if not row["pre_release_quality_flag"]]
    train_ids = set(config["split"]["train_experiments"])
    primary_train = [row["experiment_id"] for row in clean if row["experiment_id"] in train_ids]
    return {
        "schema": SCHEMA,
        "experiment_rows": list(rows),
        "summary": {
            "audited_experiment_count": len(rows),
            "flagged_experiment_ids": [row["experiment_id"] for row in flagged],
            "clean_experiment_ids": [row["experiment_id"] for row in clean],
            "primary_continuous_onset_train_experiment_ids": primary_train,
            "quality_rule_uses_only_pre_release_samples": True,
            "test_experiment_ids_opened": [],
        },
        "decision": (
            "EXCLUDE_FLAGGED_VALUE_HOLD_STREAM_FROM_PRIMARY_ONSET_FIT_"
            "RETAIN_AS_DATA_QUALITY_STRESS_EVIDENCE"
            if flagged
            else "NO_PRE_RELEASE_VALUE_HOLD_FLAG"
        ),
        "interpretation": {
            "supported": (
                "An exact-value hold affecting a majority of nodes before the declared release "
                "is a source-stream or preprocessing discontinuity, not detector-specific failure."
            ),
            "not_identified": (
                "The audit cannot distinguish acquisition dropout, value holding, or an upstream "
                "preprocessing splice without unavailable lower-level logger records."
            ),
            "method_consequence": (
                "Do not tune a detector to absorb a structurally flagged stream; preserve it as a "
                "separate robustness case and fit the exploratory onset pilot on clean train streams."
            ),
        },
    }


__all__ = ["SCHEMA", "audit_experiment", "run_orebro_release_semantics_audit"]

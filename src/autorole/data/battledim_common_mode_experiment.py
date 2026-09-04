"""Held-year BattLeDIM common-mode monitoring experiment."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.battledim import BattLeDIMData
from autorole.data.battledim_common_mode_config import (
    MECHANISMS,
    PRIVILEGED,
    REPORT_LIMITED,
)
from autorole.data.battledim_common_mode_signal import (
    CommonModeModels,
    ScheduledTrace,
    fit_common_mode_models,
    mechanism_trace,
    score_matrices,
)
from autorole.data.battledim_held_year import BattLeDIMHeldYear
from autorole.data.battledim_joint_fault_metrics import (
    FaultCase,
    evaluate_trace,
    leak_onset_mask,
    select_operating_point,
)
from autorole.data.battledim_joint_fault_signal import build_fault_case


def _tape_kwargs(config: Mapping[str, Any]) -> dict[str, int]:
    fault = config["fault_tapes"]
    return {
        "duration_steps": int(fault["duration_steps"]),
        "recovery_steps": int(fault["recovery_steps"]),
        "prefix_steps": int(fault["interval_prefix_steps"]),
        "suffix_steps": int(fault["interval_suffix_steps"]),
    }


def _development_cases(
    pressure: np.ndarray,
    models: CommonModeModels,
    config: Mapping[str, Any],
) -> list[FaultCase]:
    return [
        build_fault_case(
            pressure,
            models.spatial,
            row,
            partition_start=int(row["start_step"]),
            partition_stop=int(row["stop_step"]),
            **_tape_kwargs(config),
        )
        for row in config["development"]["controlled_tapes"]
    ]


def _evaluation_cases(
    pressure: np.ndarray,
    models: CommonModeModels,
    config: Mapping[str, Any],
) -> list[FaultCase]:
    return [
        build_fault_case(
            pressure,
            models.spatial,
            row,
            partition_start=0,
            partition_stop=int(config["evaluation"]["expected_steps"]),
            **_tape_kwargs(config),
        )
        for row in config["evaluation"]["controlled_tapes"]
    ]


def _selected_point(
    mechanism: str,
    cases: Sequence[FaultCase],
    traces: Sequence[ScheduledTrace],
    development: BattLeDIMData,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if mechanism == "exact_current_fault_label":
        return (
            {
                "grid_index": -1,
                "threshold_quantile": None,
                "threshold": 0.5,
                "positive_observations_required": 1,
                "interval_recall": 1.0,
                "mean_censored_detection_delay_steps": 0.0,
                "false_positive_observation_rate": 0.0,
                "fit_false_positive_cap_met": True,
            },
            [],
        )
    return select_operating_point(
        cases,
        [row.trace for row in traces],
        development,
        config,
    )


def _aggregate(mechanism: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    numeric_means = {
        (key if key.startswith("mean_") else f"mean_{key}"): float(
            np.mean([float(row[key]) for row in rows])
        )
        for key in (
            "full_node_step_score_auprc",
            "observed_sample_auprc",
            "interval_recall",
            "mean_censored_detection_delay_steps",
            "mean_censored_recovery_delay_steps",
            "false_positive_observation_rate",
            "healthy_alarm_node_step_rate",
            "target_switches",
            "mean_target_dwell_steps",
            "maximum_target_age_steps",
        )
    }
    return {
        "mechanism": mechanism,
        "cases": len(rows),
        **numeric_means,
        "sample_reports_per_case": int(rows[0]["sample_reports"]),
        "peer_values_consumed_per_case": int(rows[0]["peer_values_consumed"]),
        "maximum_target_dwell_steps": max(int(row["maximum_target_dwell_steps"]) for row in rows),
        "minimum_target_samples": min(int(row["minimum_target_samples"]) for row in rows),
        "maximum_target_samples": max(int(row["maximum_target_samples"]) for row in rows),
    }


def _paired_gate(
    rows: Sequence[Mapping[str, Any]],
    candidate: str,
    reference: str,
    config: Mapping[str, Any],
    *,
    dynamic: bool,
) -> dict[str, Any]:
    decision = config["decision"]
    candidate_rows = {row["case_id"]: row for row in rows if row["mechanism"] == candidate}
    reference_rows = {row["case_id"]: row for row in rows if row["mechanism"] == reference}
    if candidate_rows.keys() != reference_rows.keys() or len(candidate_rows) != 6:
        raise ValueError("BattLeDIM common-mode paired gate roster changed")
    minimum_gain = float(
        decision[
            "dynamic_minimum_case_relative_auprc_gain"
            if dynamic
            else "minimum_case_relative_auprc_gain"
        ]
    )
    case_rows = []
    for case_id in candidate_rows:
        cand, ref = candidate_rows[case_id], reference_rows[case_id]
        gain = (
            float(cand["full_node_step_score_auprc"])
            - float(ref["full_node_step_score_auprc"])
        ) / float(ref["full_node_step_score_auprc"])
        matched_work = (
            cand["sample_reports"] == ref["sample_reports"]
            and cand["peer_values_consumed"] == ref["peer_values_consumed"]
        )
        noninferior = (
            cand["interval_recall"] >= ref["interval_recall"]
            and cand["mean_censored_detection_delay_steps"]
            <= ref["mean_censored_detection_delay_steps"]
            and cand["false_positive_observation_rate"]
            <= (
                ref["false_positive_observation_rate"]
                if dynamic
                else float(decision["maximum_false_positive_observation_rate"])
            )
        )
        absolute = dynamic or (
            cand["full_node_step_score_auprc"]
            >= float(decision["minimum_absolute_auprc"])
            and cand["interval_recall"] >= float(decision["minimum_interval_recall"])
        )
        case_rows.append(
            {
                "case_id": case_id,
                "relative_auprc_gain": gain,
                "matched_report_work": matched_work,
                "task_metrics_noninferior": noninferior,
                "absolute_gate_met": absolute,
                "passed": gain >= minimum_gain and matched_work and noninferior and absolute,
            }
        )
    aggregate_candidate = _aggregate(candidate, list(candidate_rows.values()))
    aggregate_reference = _aggregate(reference, list(reference_rows.values()))
    aggregate_gain = (
        aggregate_candidate["mean_full_node_step_score_auprc"]
        - aggregate_reference["mean_full_node_step_score_auprc"]
    ) / aggregate_reference["mean_full_node_step_score_auprc"]
    aggregate_noninferior = (
        aggregate_candidate["mean_interval_recall"]
        >= aggregate_reference["mean_interval_recall"]
        and aggregate_candidate["mean_censored_detection_delay_steps"]
        <= aggregate_reference["mean_censored_detection_delay_steps"]
        and aggregate_candidate["mean_false_positive_observation_rate"]
        <= (
            aggregate_reference["mean_false_positive_observation_rate"]
            if dynamic
            else float(decision["maximum_false_positive_observation_rate"])
        )
    )
    passing = sum(row["passed"] for row in case_rows)
    return {
        "candidate": candidate,
        "reference": reference,
        "minimum_relative_auprc_gain": minimum_gain,
        "case_rows": case_rows,
        "cases_passing": passing,
        "aggregate_relative_auprc_gain": aggregate_gain,
        "aggregate_task_metrics_noninferior": aggregate_noninferior,
        "passed": (
            passing >= int(decision["minimum_evaluation_cases_passing"])
            and aggregate_gain >= minimum_gain
            and aggregate_noninferior
        ),
    }


def run_common_mode_fault_monitoring(
    development: BattLeDIMData,
    held: BattLeDIMHeldYear,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    models = fit_common_mode_models(development, config)
    development_pressure = np.asarray(development.sensors.x[:, :, 0], dtype=np.float64)
    development_cases = _development_cases(development_pressure, models, config)
    evaluation_cases = _evaluation_cases(held.pressure_m, models, config)
    development_scores = {
        case.case_id: score_matrices(
            case.corrupt_pressure,
            models.spatial,
            start=case.partition_start,
            stop=case.partition_stop,
        )
        for case in development_cases
    }
    evaluation_scores = {
        case.case_id: score_matrices(
            case.corrupt_pressure,
            models.spatial,
            start=case.partition_start,
            stop=case.partition_stop,
        )
        for case in evaluation_cases
    }
    development_selection = []
    complete_development_grid = []
    selected: dict[str, dict[str, Any]] = {}
    development_rows = []
    evaluation_rows = []
    for mechanism in MECHANISMS:
        dev_traces = [
            mechanism_trace(
                case,
                models,
                mechanism,
                *development_scores[case.case_id],
                config,
            )
            for case in development_cases
        ]
        point, grid = _selected_point(
            mechanism, development_cases, dev_traces, development, config
        )
        selected[mechanism] = point
        development_selection.append({"mechanism": mechanism, **point})
        complete_development_grid.append({"mechanism": mechanism, "rows": grid})
        for case, scheduled in zip(development_cases, dev_traces, strict=True):
            schedule = scheduled.__dict__.copy()
            schedule.pop("trace")
            development_rows.append(
                {
                    "mechanism": mechanism,
                    **evaluate_trace(
                        case,
                        scheduled.trace,
                        threshold=float(point["threshold"]),
                        persistence=int(point["positive_observations_required"]),
                        leak_onset_mask=leak_onset_mask(
                            development,
                            case.partition_start,
                            case.partition_stop,
                            int(config["metrics"]["process_onset_window_steps"]),
                        ),
                    ),
                    **schedule,
                }
            )
        for case in evaluation_cases:
            scheduled = mechanism_trace(
                case,
                models,
                mechanism,
                *evaluation_scores[case.case_id],
                config,
            )
            metrics = evaluate_trace(
                case,
                scheduled.trace,
                threshold=float(point["threshold"]),
                persistence=int(point["positive_observations_required"]),
                leak_onset_mask=leak_onset_mask(
                    held,
                    case.partition_start,
                    case.partition_stop,
                    int(config["metrics"]["process_onset_window_steps"]),
                ),
            )
            schedule = scheduled.__dict__.copy()
            schedule.pop("trace")
            evaluation_rows.append(
                {
                    "mechanism": mechanism,
                    "report_limited": mechanism in REPORT_LIMITED,
                    "privileged_diagnostic": mechanism in PRIVILEGED,
                    **metrics,
                    **schedule,
                }
            )
    aggregate_rows = [
        _aggregate(
            mechanism,
            [row for row in evaluation_rows if row["mechanism"] == mechanism],
        )
        for mechanism in MECHANISMS
    ]
    primary = _paired_gate(
        evaluation_rows,
        str(config["decision"]["primary_candidate"]),
        str(config["decision"]["primary_reference"]),
        config,
        dynamic=False,
    )
    dynamic = _paired_gate(
        evaluation_rows,
        str(config["decision"]["dynamic_candidate"]),
        str(config["decision"]["dynamic_reference"]),
        config,
        dynamic=True,
    )
    if primary["passed"] and dynamic["passed"]:
        decision = config["decision"]["if_primary_and_dynamic_pass"]
    elif primary["passed"]:
        decision = config["decision"]["if_only_primary_passes"]
    else:
        decision = config["decision"]["otherwise"]
    return {
        "schema": "autorole.battledim-common-mode-fault-monitoring-result.v1",
        "decision": decision,
        "model": {
            "model_sha256": models.model_sha256,
            "confirmation_trigger": models.confirmation_trigger,
            "common_slope_minimum": float(np.min(models.common_slope)),
            "common_slope_median": float(np.median(models.common_slope)),
            "common_slope_maximum": float(np.max(models.common_slope)),
        },
        "development_selection": development_selection,
        "development_rows": development_rows,
        "complete_development_grid": complete_development_grid,
        "evaluation_rows": evaluation_rows,
        "aggregate_rows": aggregate_rows,
        "primary_gate": primary,
        "dynamic_gate": dynamic,
        "fault_tapes": {
            "development": [
                {
                    "case_id": case.case_id,
                    "tape_sha256": case.tape_sha256,
                    "intervals": [row.__dict__ for row in case.intervals],
                }
                for case in development_cases
            ],
            "evaluation": [
                {
                    "case_id": case.case_id,
                    "tape_sha256": case.tape_sha256,
                    "intervals": [row.__dict__ for row in case.intervals],
                }
                for case in evaluation_cases
            ],
        },
        "boundaries": config["boundaries"],
    }


__all__ = ["run_common_mode_fault_monitoring"]

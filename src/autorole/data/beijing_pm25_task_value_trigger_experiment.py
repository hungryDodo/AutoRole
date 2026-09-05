"""Frozen Beijing contextual/task-value wake-trigger pilot."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Mapping

import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace
from autorole.data.beijing_pm25_access import fit_shared_trigger
from autorole.data.beijing_pm25_active_access import AccessCondition, run_active_access_arm
from autorole.data.beijing_pm25_active_access_factorial import _loss, _mean
from autorole.data.beijing_pm25_hybrid_attribution import freeze_periodic_event_actions
from autorole.data.beijing_pm25_hybrid_sampling import (
    fit_residual_sensing_graph,
    freeze_hybrid_actions,
)
from autorole.data.beijing_pm25_persistence_hazard import (
    freeze_future_next_report_oracle,
    run_persistence_oracle_arm,
)
from autorole.data.beijing_pm25_persistence_hazard_experiment import _candidate_check
from autorole.data.beijing_pm25_state_space import fit_model, normalized
from autorole.data.beijing_pm25_task_value_trigger import (
    AGE_CAP,
    CALIBRATION_BLOCK_STEPS,
    FEATURE_NAMES,
    MODEL_MODES,
    RUN_CAP,
    VALUE_WEIGHT_CAP,
    fit_robust_wake_cutoff,
    fit_wake_value_model,
    freeze_wake_value_actions,
    run_wake_value_arm,
)


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_task_value_trigger.yaml")
EXPECTED_SEEDS = (2026090501, 2026090502)
ACTION_FAMILIES = (
    "periodic3_event_no_burst", "local_burst1_fixed", "future_next_report_oracle",
    "contextual_report_wake", "task_value_weighted_wake",
)
DECODERS = ("received_only", "naive_silence")
CANDIDATES = ("contextual_report_wake", "task_value_weighted_wake")
WORK_FIELDS = (
    "total_tx_bytes", "total_rx_bytes", "total_listener_slot_node_units",
    "maximum_endpoint_tx_bytes", "maximum_endpoint_rx_bytes",
)
PAIR_FIELDS = (
    "action_sha256", "transport_sha256", "sensing_attempts", "successful_senses",
    "measurement_frames_requested", "status_frames_requested", "measurement_tx_attempts",
    "status_tx_attempts", "retry_attempts", "failed_frames", *WORK_FIELDS,
)


def load_task_value_trigger_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    parent, source, task = value.get("parent", {}), value.get("source", {}), value.get("task", {})
    model, wake = value.get("model", {}), value.get("wake_models", {})
    calibration, matrix = value.get("calibration", {}), value.get("matrix", {})
    transport, decision, limits = (
        value.get("transport", {}), value.get("decision", {}), value.get("limits", {}),
    )
    if (
        value.get("schema") != "autorole.beijing_pm25_task_value_trigger"
        or value.get("schema_version") != 1
        or value.get("id") != "beijing_pm25_task_value_trigger_v1"
        or value.get("output_json")
        != "outputs/p1r_beijing/beijing_pm25_task_value_trigger_v1.json"
        or parent.get("result")
        != "outputs/p1r_beijing/beijing_pm25_persistence_hazard_v1.json"
        or parent.get("sha256")
        != "f44724acdb7ef4db767d772e9062059b00e38ba78721475ad3e1a55b5e7c2362"
        or parent.get("decision") != "STOP_BEIJING_PERSISTENCE_HAZARD"
        or source.get("dataset_id") != "beijing_air_quality"
        or source.get("archive_relative_to_data_root")
        != "beijing_air_quality/_downloads/beijing+multi+site+air+quality+data.zip"
        or source.get("consumed_audit_reopened") is not False
        or source.get("fresh_evaluation_reopened") is not False
        or task.get("target")
        != "one_hour_ahead_normalized_pm25_at_every_observed_target_station"
        or task.get("model") != "train_fitted_full_VAR1_Kalman"
        or float(task.get("event_trigger_rate", -1)) != 0.25
        or float(task.get("pm25_quantum_ug_m3", -1)) != 0.1
        or task.get("local_cut") != "current_local_event_changes_only_own_next_ordinal_activity"
        or float(model.get("ridge", -1)) != 0.01
        or float(model.get("measurement_variance_fraction_of_process_diagonal", -1)) != 0.05
        or float(model.get("minimum_variance", -1)) != 1.0e-6
        or tuple(wake.get("modes", ())) != MODEL_MODES
        or wake.get("fit_range") != "mechanism_fit"
        or wake.get("source_policy") != "local_burst1"
        or float(wake.get("ridge", -1)) != 0.05
        or int(wake.get("run_cap", -1)) != RUN_CAP
        or int(wake.get("nonreport_age_cap", -1)) != AGE_CAP
        or tuple(wake.get("features", ())) != FEATURE_NAMES[:10] + ("station_0_to_10_one_hot",)
        or wake.get("task_value_label")
        != "reliable_full_decoder_leave_one_report_out_next_target_sse_reduction"
        or wake.get("task_value_positive_weight")
        != "one_plus_nonnegative_value_over_positive_median_capped_at_10"
        or wake.get("actor_sees_task_value_or_future_report") is not False
        or float(calibration.get("sensing_ratio_cap_per_block", -1)) != 0.85
        or int(calibration.get("block_steps", -1)) != CALIBRATION_BLOCK_STEPS
        or int(calibration.get("candidate_score_quantiles", -1)) != 100
        or tuple(calibration.get("quantile_interval", ())) != (0.05, 0.99)
        or calibration.get("include_no_wake_cutoff") is not True
        or tuple(calibration.get("tie_break", ()))
        != ("closest_overall_ratio_to_cap", "lower_cutoff")
        or tuple(matrix.get("action_families", ())) != ACTION_FAMILIES
        or tuple(matrix.get("decoders", ())) != DECODERS
        or int(matrix.get("expected_rows", -1)) != 20
        or tuple(transport.get("transport_seeds", ())) != EXPECTED_SEEDS
        or transport.get("outcome_namespace") != "beijing_pm25_task_value_trigger_v1"
        or transport.get("evidence_class") != "aggregate_iid_direct_star_not_native_radio"
        or float(transport.get("attempt_success_probability", -1)) != 0.9
        or int(transport.get("maximum_retries", -1)) != 1
        or tuple(int(transport.get(key, -1)) for key in (
            "frame_overhead_bytes", "measurement_payload_bytes",
            "status_payload_bytes", "ack_frame_bytes",
        )) != (9, 2, 1, 4)
        or float(decision.get("minimum_fraction_of_fixed_burst_gain", -1)) != 0.8
        or float(decision.get("maximum_sensing_ratio_to_fixed_burst", -1)) != 0.85
        or decision.get("require_all_communication_axes_not_above_fixed_burst") is not True
        or decision.get("require_both_decoders") is not True
        or tuple(decision.get("candidate_tie_break", ()))
        != ("highest_minimum_retained_gain_fraction", "lower_sensing", "arm_id")
        or int(decision.get("expand_transport_seeds_on_pass", -1)) != 8
        or limits.get("mechanism_select_two_seed_pilot_only") is not True
        or limits.get("future_next_report_oracle_admission_eligible") is not False
        or limits.get("no_consumed_audit_reopen") is not True
        or limits.get("no_fresh_year_reopen") is not True
        or limits.get("no_selection_fit_or_cutoff_recalibration") is not True
        or limits.get(
            "no_native_radio_airtime_energy_role_collaboration_learner_firmware_hardware_deployment_or_ui_claim"
        ) is not True
    ):
        raise ValueError("Beijing task-value-trigger boundary changed")
    expected = {
        "model_fit": ("2013-03-01T00:00:00", "2014-03-01T00:00:00"),
        "mechanism_fit": ("2014-03-01T00:00:00", "2014-09-01T00:00:00"),
        "mechanism_select": ("2014-09-01T00:00:00", "2015-03-01T00:00:00"),
        "consumed_audit": ("2015-03-01T00:00:00", "2016-03-01T00:00:00"),
        "fresh_evaluation": ("2016-03-01T00:00:00", "2017-03-01T00:00:00"),
    }
    if any(tuple(source.get(key, ())) != interval for key, interval in expected.items()):
        raise ValueError("Beijing task-value-trigger source split changed")
    return value


def _ranges(config: Mapping[str, object]) -> dict[str, tuple[datetime, datetime]]:
    source = config["source"]
    return {
        key: tuple(datetime.fromisoformat(str(value)) for value in source[key])  # type: ignore[index]
        for key in ("model_fit", "mechanism_fit", "mechanism_select")
    }  # type: ignore[return-value]


def _arm(action: str, decoder: str) -> str:
    return f"{action}__{decoder}"


def _model_manifest(value) -> dict[str, object]:
    return {
        "mode": value.mode, "coefficients": list(value.coefficients),
        "feature_mean": list(value.feature_mean), "feature_scale": list(value.feature_scale),
        "ridge": value.ridge, "fit_examples": value.fit_examples,
        "fit_positive_fraction": value.fit_positive_fraction, "fit_auc": value.fit_auc,
        "fit_brier": value.fit_brier, "positive_value_median": value.positive_value_median,
        "mean_positive_weight": value.mean_positive_weight, "sha256": value.sha256,
        "fit_task_value_positive_fraction": value.fit_task_value_positive_fraction,
        "positive_label_nonpositive_value_fraction":
        value.positive_label_nonpositive_value_fraction,
    }


def _calibration_manifest(value) -> dict[str, object]:
    return {
        "mode": value.mode, "cutoff": value.cutoff,
        "sensing_ratio_cap": value.sensing_ratio_cap,
        "overall_fit_sensing_ratio": value.overall_fit_sensing_ratio,
        "maximum_block_sensing_ratio": value.maximum_block_sensing_ratio,
        "minimum_block_sensing_ratio": value.minimum_block_sensing_ratio,
        "block_steps": value.block_steps, "candidate_cutoffs": value.candidate_cutoffs,
        "action_sha256": value.action_sha256,
    }


def _run_rows(trace, forecast, trigger, actions, config):
    condition = AccessCondition("dedicated", _loss(config))
    rows = []
    for seed_value in config["transport"]["transport_seeds"]:  # type: ignore[index]
        seed = int(seed_value)
        for action_name in ACTION_FAMILIES:
            paired = []
            for decoder in DECODERS:
                action = actions[action_name]
                kwargs = {
                    "transport_seed": seed,
                    "outcome_namespace": str(config["transport"]["outcome_namespace"]),  # type: ignore[index]
                }
                if action_name == "future_next_report_oracle":
                    row, _ = run_persistence_oracle_arm(
                        trace, forecast, trigger, action, condition, decoder, **kwargs,
                    )
                elif action_name in CANDIDATES:
                    row, _ = run_wake_value_arm(
                        trace, forecast, trigger, action, condition, decoder, **kwargs,
                    )
                else:
                    row, _ = run_active_access_arm(
                        trace, forecast, trigger, action, condition, decoder, **kwargs,
                    )
                row.update({"arm": _arm(action_name, decoder), "transport_seed": seed})
                rows.append(row)
                paired.append(row)
            for field in PAIR_FIELDS:
                if len({str(row[field]) for row in paired}) != 1:
                    raise AssertionError(f"task-value decoder changed paired field: {action_name}/{field}")
    if len(rows) != int(config["matrix"]["expected_rows"]):  # type: ignore[index]
        raise AssertionError("Beijing task-value-trigger row count changed")
    return rows


def run_task_value_trigger_experiment(
    trace: BeijingPM25Trace, config: Mapping[str, object], parent: Mapping[str, object],
) -> dict[str, object]:
    if parent.get("decision") != config["parent"]["decision"]:  # type: ignore[index]
        raise ValueError("Beijing task-value-trigger parent changed")
    ranges = _ranges(config)
    forecast = fit_model(trace, ranges["model_fit"][1], config)
    design = normalized(trace, forecast, float(config["task"]["pm25_quantum_ug_m3"]))  # type: ignore[index]
    trigger = fit_shared_trigger(
        design, *ranges["model_fit"], *ranges["mechanism_fit"],
        ridge=float(config["model"]["ridge"]),  # type: ignore[index]
    )
    graph = fit_residual_sensing_graph(
        design, forecast, *ranges["mechanism_fit"], neighborhood_size=6, sentinel_count=3,
    )
    if graph.sha256 != parent["sensing_graph_sha256"]:
        raise ValueError("Beijing task-value-trigger sensing graph changed")
    scale = float(parent["threshold_scale"])
    fit_fixed = freeze_hybrid_actions(
        design, trigger, graph, *ranges["mechanism_fit"],
        policy="local_burst1", threshold_scale=scale,
    )
    models = {
        mode: fit_wake_value_model(
            design, trigger, forecast, fit_fixed, mode=mode,
            ridge=float(config["wake_models"]["ridge"]),  # type: ignore[index]
        )
        for mode in MODEL_MODES
    }
    calibrated = {
        mode: fit_robust_wake_cutoff(
            design, trigger, models[mode], fit_fixed, *ranges["mechanism_fit"],
            threshold_scale=scale,
            sensing_ratio_cap=float(config["calibration"]["sensing_ratio_cap_per_block"]),  # type: ignore[index]
            block_steps=int(config["calibration"]["block_steps"]),  # type: ignore[index]
            quantile_count=int(config["calibration"]["candidate_score_quantiles"]),  # type: ignore[index]
        )
        for mode in MODEL_MODES
    }
    fixed = freeze_hybrid_actions(
        design, trigger, graph, *ranges["mechanism_select"],
        policy="local_burst1", threshold_scale=scale,
    )
    actions = {
        "periodic3_event_no_burst": freeze_periodic_event_actions(
            design, trigger, *ranges["mechanism_select"], threshold_scale=scale,
        ),
        "local_burst1_fixed": fixed,
        "future_next_report_oracle": freeze_future_next_report_oracle(design, trigger, fixed),
        "contextual_report_wake": freeze_wake_value_actions(
            design, trigger, models["contextual_report"], *ranges["mechanism_select"],
            threshold_scale=scale, wake_cutoff=calibrated["contextual_report"][0].cutoff,
        ),
        "task_value_weighted_wake": freeze_wake_value_actions(
            design, trigger, models["task_value_weighted"], *ranges["mechanism_select"],
            threshold_scale=scale, wake_cutoff=calibrated["task_value_weighted"][0].cutoff,
        ),
    }
    rows = _run_rows(design, forecast, trigger, actions, config)
    aggregates = {
        _arm(action, decoder): _mean([
            row for row in rows if row["arm"] == _arm(action, decoder)
        ])
        for action in ACTION_FAMILIES for decoder in DECODERS
    }
    checks = {
        action: {
            decoder: _candidate_check(
                aggregates[_arm(action, decoder)],
                aggregates[_arm("local_burst1_fixed", decoder)],
                aggregates[_arm("periodic3_event_no_burst", decoder)], config,
            )
            for decoder in DECODERS
        }
        for action in ("future_next_report_oracle", *CANDIDATES)
    }
    passing = [
        action for action in CANDIDATES
        if all(all(bool(row[key]) for key in (
            "retains_task_gain", "reduces_sensing", "work_not_above_fixed_burst",
        )) for row in checks[action].values())
    ]
    selected = min(
        passing,
        key=lambda action: (
            -min(float(row["fraction_of_fixed_burst_gain"]) for row in checks[action].values()),
            float(aggregates[_arm(action, "received_only")]["steady_sensing_attempts"]), action,
        ),
    ) if passing else None
    decision = (
        "BEIJING_TASK_VALUE_TRIGGER_EXPAND" if selected
        else "STOP_BEIJING_TASK_VALUE_TRIGGER"
    )
    return {
        "schema": "autorole.beijing_pm25_task_value_trigger.result.v1",
        "decision": decision,
        "selected_candidate": selected,
        "threshold_scale": scale,
        "sensing_graph_sha256": graph.sha256,
        "wake_models": {mode: _model_manifest(value) for mode, value in models.items()},
        "calibrations": {
            mode: _calibration_manifest(value[0]) for mode, value in calibrated.items()
        },
        "action_summary": {
            name: {
                "action_sha256": action.action_sha256,
                "sensing_attempts": sum(len(step.active) for step in action.steps),
                "reports": sum(len(step.measurements) for step in action.steps),
                "admission_eligible": bool(getattr(action, "admission_eligible", True)),
            }
            for name, action in actions.items()
        },
        "rows": rows,
        "aggregates": aggregates,
        "candidate_checks": checks,
        "passing_candidates": passing,
        "root_cause": {
            "future_useful_wake_opportunity_exists": all(
                bool(row["retains_task_gain"] and row["reduces_sensing"])
                for row in checks["future_next_report_oracle"].values()
            ),
            "context_capacity_improves_over_rejected_hazard":
            models["contextual_report"].fit_auc
            > float(parent["hazard_models"]["severity_run"]["fit_auc"]),
            "task_value_weighting_selected": selected == "task_value_weighted_wake",
        },
        "boundaries": {
            "consumed_audit_reopened": False,
            "fresh_year_reopened": False,
            "future_next_report_oracle_admission_eligible": False,
            "aggregate_iid_direct_star": True,
            "native_radio_or_energy": False,
            "role_or_collaboration": False,
        },
    }


__all__ = [
    "ACTION_FAMILIES", "CANDIDATES", "DECODERS", "DEFAULT_CONFIG",
    "load_task_value_trigger_config", "run_task_value_trigger_experiment",
]

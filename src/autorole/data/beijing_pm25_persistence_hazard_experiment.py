"""Bounded Beijing fit-only persistence-hazard pilot."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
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
    HAZARD_MODES,
    PROBABILITY_CUTOFF,
    RUN_CAP,
    fit_persistence_hazard,
    freeze_hazard_actions,
    run_hazard_arm,
)
from autorole.data.beijing_pm25_state_space import fit_model, normalized


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_persistence_hazard.yaml")
EXPECTED_SEEDS = (2026090501, 2026090502)
ACTION_FAMILIES = (
    "periodic3_event_no_burst",
    "local_burst1_fixed",
    "hazard_severity_p50",
    "hazard_severity_run_p50",
)
DECODERS = ("received_only", "naive_silence")
WORK_FIELDS = (
    "total_tx_bytes", "total_rx_bytes", "total_listener_slot_node_units",
    "maximum_endpoint_tx_bytes", "maximum_endpoint_rx_bytes",
)
PAIR_FIELDS = (
    "action_sha256", "transport_sha256", "sensing_attempts", "successful_senses",
    "measurement_frames_requested", "status_frames_requested", "measurement_tx_attempts",
    "status_tx_attempts", "retry_attempts", "failed_frames", *WORK_FIELDS,
)


def load_persistence_hazard_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    parent, source, task = value.get("parent", {}), value.get("source", {}), value.get("task", {})
    model, hazard = value.get("model", {}), value.get("hazard", {})
    matrix, transport = value.get("matrix", {}), value.get("transport", {})
    decision, limits = value.get("decision", {}), value.get("limits", {})
    if (
        value.get("schema") != "autorole.beijing_pm25_persistence_hazard"
        or value.get("schema_version") != 1
        or value.get("id") != "beijing_pm25_persistence_hazard_v1"
        or value.get("output_json")
        != "outputs/p1r_beijing/beijing_pm25_persistence_hazard_v1.json"
        or parent.get("result")
        != "outputs/p1r_beijing/beijing_pm25_hybrid_attribution_v1.json"
        or parent.get("sha256")
        != "1df317497e3a07ec75cb7081bed62b2ec2fab2656f997dd339715fe32f048d51"
        or parent.get("decision") != "BEIJING_LOCAL_PERSISTENCE_MECHANISM_SUPPORTED"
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
        or hazard.get("fit_range") != "mechanism_fit"
        or hazard.get("source_policy") != "local_burst1"
        or hazard.get("source_threshold") != "parent_frozen_threshold_scale"
        or tuple(hazard.get("modes", ())) != HAZARD_MODES
        or hazard.get("severity_feature") != "log_current_event_score_over_frozen_threshold"
        or hazard.get("run_feature") != "bounded_prior_consecutive_report_count"
        or int(hazard.get("run_cap", -1)) != RUN_CAP
        or float(hazard.get("ridge", -1)) != 0.01
        or float(hazard.get("probability_cutoff", -1)) != PROBABILITY_CUTOFF
        or hazard.get("cutoff_sweep") is not False
        or hazard.get("bootstrap_lease") is not False
        or tuple(matrix.get("action_families", ())) != ACTION_FAMILIES
        or tuple(matrix.get("decoders", ())) != DECODERS
        or int(matrix.get("expected_rows", -1)) != 16
        or tuple(transport.get("transport_seeds", ())) != EXPECTED_SEEDS
        or transport.get("outcome_namespace") != "beijing_pm25_persistence_hazard_pilot_v1"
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
        or int(decision.get("expand_transport_seeds_on_pass", -1)) != 8
        or limits.get("mechanism_select_two_seed_pilot_only") is not True
        or limits.get("no_consumed_audit_reopen") is not True
        or limits.get("no_fresh_year_reopen") is not True
        or limits.get("no_threshold_sweep") is not True
        or limits.get(
            "no_native_radio_airtime_energy_role_collaboration_learner_firmware_hardware_deployment_or_ui_claim"
        ) is not True
    ):
        raise ValueError("Beijing persistence-hazard boundary changed")
    expected = {
        "model_fit": ("2013-03-01T00:00:00", "2014-03-01T00:00:00"),
        "mechanism_fit": ("2014-03-01T00:00:00", "2014-09-01T00:00:00"),
        "mechanism_select": ("2014-09-01T00:00:00", "2015-03-01T00:00:00"),
        "consumed_audit": ("2015-03-01T00:00:00", "2016-03-01T00:00:00"),
        "fresh_evaluation": ("2016-03-01T00:00:00", "2017-03-01T00:00:00"),
    }
    if any(tuple(source.get(key, ())) != interval for key, interval in expected.items()):
        raise ValueError("Beijing persistence-hazard source split changed")
    return value


def _ranges(config: Mapping[str, object]) -> dict[str, tuple[datetime, datetime]]:
    source = config["source"]
    return {
        key: tuple(datetime.fromisoformat(str(value)) for value in source[key])  # type: ignore[index]
        for key in ("model_fit", "mechanism_fit", "mechanism_select")
    }  # type: ignore[return-value]


def _arm(action: str, decoder: str) -> str:
    return f"{action}__{decoder}"


def _candidate_check(
    candidate: Mapping[str, float], fixed: Mapping[str, float],
    no_burst: Mapping[str, float], config: Mapping[str, object],
) -> dict[str, float | bool]:
    fixed_gain = 1.0 - fixed["full_field_mse"] / no_burst["full_field_mse"]
    candidate_gain = 1.0 - candidate["full_field_mse"] / no_burst["full_field_mse"]
    fraction = candidate_gain / fixed_gain if fixed_gain > 0 else -math.inf
    decision = config["decision"]
    return {
        "fixed_burst_gain": fixed_gain,
        "candidate_gain": candidate_gain,
        "fraction_of_fixed_burst_gain": fraction,
        "sensing_ratio_to_fixed_burst": candidate["steady_sensing_attempts"]
        / fixed["steady_sensing_attempts"],
        "retains_task_gain": fraction
        >= float(decision["minimum_fraction_of_fixed_burst_gain"]),  # type: ignore[index]
        "reduces_sensing": candidate["steady_sensing_attempts"]
        <= fixed["steady_sensing_attempts"]
        * float(decision["maximum_sensing_ratio_to_fixed_burst"]),  # type: ignore[index]
        "work_not_above_fixed_burst": all(candidate[field] <= fixed[field] for field in WORK_FIELDS),
    }


def _model_manifest(value) -> dict[str, object]:
    return {
        "mode": value.mode,
        "coefficients": list(value.coefficients),
        "feature_mean": list(value.feature_mean),
        "feature_scale": list(value.feature_scale),
        "ridge": value.ridge,
        "probability_cutoff": value.probability_cutoff,
        "fit_examples": value.fit_examples,
        "fit_positive_fraction": value.fit_positive_fraction,
        "fit_auc": value.fit_auc,
        "fit_brier": value.fit_brier,
        "sha256": value.sha256,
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
                if action_name.startswith("hazard_"):
                    row, _ = run_hazard_arm(
                        trace, forecast, trigger, action, condition, decoder,
                        transport_seed=seed,
                        outcome_namespace=str(config["transport"]["outcome_namespace"]),  # type: ignore[index]
                    )
                else:
                    row, _ = run_active_access_arm(
                        trace, forecast, trigger, action, condition, decoder,
                        transport_seed=seed,
                        outcome_namespace=str(config["transport"]["outcome_namespace"]),  # type: ignore[index]
                    )
                row.update({"arm": _arm(action_name, decoder), "transport_seed": seed})
                rows.append(row)
                paired.append(row)
            for field in PAIR_FIELDS:
                if len({str(row[field]) for row in paired}) != 1:
                    raise AssertionError(f"hazard decoder changed paired field: {action_name}/{field}")
    if len(rows) != int(config["matrix"]["expected_rows"]):  # type: ignore[index]
        raise AssertionError("Beijing persistence-hazard row count changed")
    return rows


def run_persistence_hazard_experiment(
    trace: BeijingPM25Trace, config: Mapping[str, object], parent: Mapping[str, object],
) -> dict[str, object]:
    if parent.get("decision") != config["parent"]["decision"]:  # type: ignore[index]
        raise ValueError("Beijing persistence-hazard parent changed")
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
        raise ValueError("Beijing persistence-hazard sensing graph changed")
    scale = float(parent["threshold_scale"])
    fixed_fit = freeze_hybrid_actions(
        design, trigger, graph, *ranges["mechanism_fit"],
        policy="local_burst1", threshold_scale=scale,
    )
    models = {
        mode: fit_persistence_hazard(
            design, trigger, fixed_fit, mode=mode,
            ridge=float(config["hazard"]["ridge"]),  # type: ignore[index]
        )
        for mode in HAZARD_MODES
    }
    actions = {
        "periodic3_event_no_burst": freeze_periodic_event_actions(
            design, trigger, *ranges["mechanism_select"], threshold_scale=scale,
        ),
        "local_burst1_fixed": freeze_hybrid_actions(
            design, trigger, graph, *ranges["mechanism_select"],
            policy="local_burst1", threshold_scale=scale,
        ),
        "hazard_severity_p50": freeze_hazard_actions(
            design, trigger, models["severity_only"], *ranges["mechanism_select"],
            threshold_scale=scale,
        ),
        "hazard_severity_run_p50": freeze_hazard_actions(
            design, trigger, models["severity_run"], *ranges["mechanism_select"],
            threshold_scale=scale,
        ),
    }
    rows = _run_rows(design, forecast, trigger, actions, config)
    grouped = {
        _arm(action, decoder): [
            row for row in rows if row["arm"] == _arm(action, decoder)
        ]
        for action in ACTION_FAMILIES for decoder in DECODERS
    }
    aggregates = {arm: _mean(group) for arm, group in grouped.items()}
    checks = {}
    for candidate in ("hazard_severity_p50", "hazard_severity_run_p50"):
        checks[candidate] = {
            decoder: _candidate_check(
                aggregates[_arm(candidate, decoder)],
                aggregates[_arm("local_burst1_fixed", decoder)],
                aggregates[_arm("periodic3_event_no_burst", decoder)], config,
            )
            for decoder in DECODERS
        }
    passed = [
        candidate for candidate, by_decoder in checks.items()
        if all(all(bool(row[key]) for key in (
            "retains_task_gain", "reduces_sensing", "work_not_above_fixed_burst",
        )) for row in by_decoder.values())
    ]
    severity = aggregates[_arm("hazard_severity_p50", "received_only")]
    recurrent = aggregates[_arm("hazard_severity_run_p50", "received_only")]
    recurrent_dominates = bool(
        recurrent["full_field_mse"] <= severity["full_field_mse"]
        and recurrent["steady_sensing_attempts"] <= severity["steady_sensing_attempts"]
        and all(recurrent[field] <= severity[field] for field in WORK_FIELDS)
    )
    decision = (
        "BEIJING_PERSISTENCE_HAZARD_EXPAND"
        if passed else "STOP_BEIJING_PERSISTENCE_HAZARD"
    )
    return {
        "schema": "autorole.beijing_pm25_persistence_hazard.result.v1",
        "decision": decision,
        "threshold_scale": scale,
        "sensing_graph_sha256": graph.sha256,
        "hazard_models": {mode: _model_manifest(value) for mode, value in models.items()},
        "action_summary": {
            name: {
                "action_sha256": action.action_sha256,
                "sensing_attempts": sum(len(step.active) for step in action.steps),
                "reports": sum(len(step.measurements) for step in action.steps),
                "hazard_decisions": getattr(action, "hazard_decisions", None),
                "wake_decisions": getattr(action, "wake_decisions", None),
            }
            for name, action in actions.items()
        },
        "rows": rows,
        "aggregates": aggregates,
        "candidate_checks": checks,
        "passing_candidates": passed,
        "recurrent_dominates_severity_only": recurrent_dominates,
        "root_cause": {
            "classification_objective_matches_reconstruction_value": False,
            "run_feature_improves_fit_auc": models["severity_run"].fit_auc
            > models["severity_only"].fit_auc,
            "run_feature_establishes_recurrent_task_value": recurrent_dominates,
            "probability_cutoff_tuning_opened": False,
        },
        "boundaries": {
            "consumed_audit_reopened": False,
            "fresh_year_reopened": False,
            "aggregate_iid_direct_star": True,
            "native_radio_or_energy": False,
            "role_or_collaboration": False,
        },
    }


__all__ = [
    "ACTION_FAMILIES", "DECODERS", "DEFAULT_CONFIG", "_candidate_check",
    "load_persistence_hazard_config", "run_persistence_hazard_experiment",
]

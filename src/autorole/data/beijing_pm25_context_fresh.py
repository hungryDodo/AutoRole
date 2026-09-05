"""Untouched-year confirmation for frozen Beijing contextual wake triggers."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Mapping

import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace
from autorole.data.beijing_pm25_access import fit_shared_trigger
from autorole.data.beijing_pm25_active_access import AccessCondition, run_active_access_arm
from autorole.data.beijing_pm25_active_access_factorial import _comparison, _groups, _loss, _mean
from autorole.data.beijing_pm25_context_features import fit_context_feature_models
from autorole.data.beijing_pm25_hybrid_attribution import freeze_periodic_event_actions
from autorole.data.beijing_pm25_hybrid_sampling import (
    fit_residual_sensing_graph, freeze_hybrid_actions,
)
from autorole.data.beijing_pm25_persistence_hazard_experiment import _candidate_check
from autorole.data.beijing_pm25_state_space import fit_model, normalized
from autorole.data.beijing_pm25_task_value_replication import (
    DECODERS, EXPECTED_SEEDS, PAIR_FIELDS,
)
from autorole.data.beijing_pm25_task_value_trigger import (
    fit_robust_wake_cutoff, freeze_wake_value_actions, run_wake_value_arm,
)
from autorole.data.beijing_pm25_task_value_trigger_experiment import (
    _calibration_manifest, _model_manifest,
)


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_context_fresh_confirmation.yaml")
CANDIDATE_ACTIONS = {
    "portable_local_state": "portable_local_state_wake",
    "portable_plus_calendar": "portable_plus_calendar_wake",
}
ACTIONS = (
    "periodic3_event_no_burst", "local_burst1_fixed", *CANDIDATE_ACTIONS.values(),
)
TRUE_WORK_FIELDS = (
    "measurement_frames_requested", "status_frames_requested", "measurement_tx_attempts",
    "status_tx_attempts", "retry_attempts", "collision_attempts", "total_tx_bytes",
    "total_rx_bytes", "total_listener_slot_node_units", "maximum_endpoint_tx_bytes",
    "maximum_endpoint_rx_bytes",
)


def load_context_fresh_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    parent, source, task = value.get("parent", {}), value.get("source", {}), value.get("task", {})
    model, candidates = value.get("model", {}), value.get("frozen_candidates", {})
    matrix, transport = value.get("matrix", {}), value.get("transport", {})
    decision, limits = value.get("decision", {}), value.get("limits", {})
    if (
        value.get("schema") != "autorole.beijing_pm25_context_fresh_confirmation"
        or value.get("schema_version") != 1
        or value.get("id") != "beijing_pm25_context_fresh_confirmation_v1"
        or value.get("output_json")
        != "outputs/p1r_beijing/beijing_pm25_context_fresh_confirmation_v1.json"
        or parent.get("result")
        != "outputs/p1r_beijing/beijing_pm25_context_feature_attribution_v1.json"
        or parent.get("sha256")
        != "c906f8f5814456a7322926f578237ab96278665ae8ff79b9b65fa395172695ff"
        or parent.get("raw_decision") != "BEIJING_CALENDAR_CONTEXT_TRIGGER_ONLY"
        or parent.get("interpreted_state") != "BEIJING_CONTEXT_FEATURE_GATE_REWORK"
        or float(parent.get("threshold_scale", -1)) != 0.3631426426418069
        or parent.get("sensing_graph_sha256")
        != "444c6bf13c40e95caa893a65e1e540f92e02dfb36d9010c3afec845a825e6247"
        or source.get("dataset_id") != "beijing_air_quality"
        or source.get("archive_relative_to_data_root")
        != "beijing_air_quality/_downloads/beijing+multi+site+air+quality+data.zip"
        or source.get("consumed_audit_opened_by_this_run") is not False
        or source.get("fresh_evaluation_reopened") is not True
        or source.get("fresh_evaluation_open_once") is not True
        or task.get("target")
        != "one_hour_ahead_normalized_pm25_at_every_observed_target_station"
        or task.get("model") != "train_fitted_full_VAR1_Kalman"
        or float(task.get("event_trigger_rate", -1)) != 0.25
        or float(task.get("pm25_quantum_ug_m3", -1)) != 0.1
        or task.get("local_cut") != "current_local_event_changes_only_own_next_ordinal_activity"
        or float(model.get("ridge", -1)) != 0.01
        or float(model.get("measurement_variance_fraction_of_process_diagonal", -1)) != 0.05
        or float(model.get("minimum_variance", -1)) != 1.0e-6
        or tuple(candidates.get("groups", ())) != tuple(CANDIDATE_ACTIONS)
        or candidates.get("source_policy") != "local_burst1"
        or candidates.get("model_fit_range") != "mechanism_fit"
        or float(candidates.get("ridge", -1)) != 0.05
        or candidates.get("portable_local_state_model_sha256")
        != "9f17f32d415d516d2667df2ce3bdd8ab3c4920fe3c466185e0e2e77a12d6cfb0"
        or float(candidates.get("portable_local_state_cutoff", -1)) != 0.3743289213952128
        or candidates.get("portable_plus_calendar_model_sha256")
        != "068236f04a66b8d1d3f9957966087b9b7e0b5e2d3ab2588fa640bd658618f7d3"
        or float(candidates.get("portable_plus_calendar_cutoff", -1)) != 0.39639909843688137
        or candidates.get("fresh_fit_recalibration_or_selection") is not False
        or matrix.get("range") != "fresh_evaluation"
        or tuple(matrix.get("action_families", ())) != ACTIONS
        or tuple(matrix.get("decoders", ())) != DECODERS
        or int(matrix.get("expected_rows", -1)) != 64
        or tuple(transport.get("transport_seeds", ())) != EXPECTED_SEEDS
        or transport.get("outcome_namespace") != "beijing_pm25_task_value_trigger_v1"
        or transport.get("evidence_class") != "aggregate_iid_direct_star_not_native_radio"
        or float(transport.get("attempt_success_probability", -1)) != 0.9
        or int(transport.get("maximum_retries", -1)) != 1
        or tuple(int(transport.get(key, -1)) for key in (
            "frame_overhead_bytes", "measurement_payload_bytes",
            "status_payload_bytes", "ack_frame_bytes",
        )) != (9, 2, 1, 4)
        or decision.get("evaluate_candidates_independently") is not True
        or decision.get("no_post_fresh_arm_selection") is not True
        or float(decision.get("minimum_fraction_of_fixed_burst_gain", -1)) != 0.8
        or float(decision.get("maximum_sensing_ratio_to_fixed_burst", -1)) != 0.85
        or int(decision.get("minimum_positive_transport_seeds", -1)) != 6
        or float(decision.get("minimum_positive_days_fraction", -1))
        != 0.6666666666666666
        or decision.get("require_seed_and_daily_bootstrap_lower_above_zero") is not True
        or decision.get("require_aggregate_work_not_above_fixed_burst") is not True
        or decision.get("require_every_seed_true_work_not_above_fixed_burst") is not True
        or decision.get("failed_frames_are_reliability_not_work") is not True
        or decision.get("report_failure_count_and_rate_without_posthoc_threshold") is not True
        or decision.get("require_both_decoders") is not True
        or limits.get("fresh_year_opened_only_after_consumed_replication_and_root_cause") is not True
        or limits.get("no_fresh_fit_recalibration_model_or_arm_selection") is not True
        or limits.get("naive_silence_is_approximate_not_exact_mmse") is not True
        or limits.get(
            "no_native_radio_airtime_energy_role_collaboration_learner_firmware_hardware_deployment_or_ui_claim"
        ) is not True
    ):
        raise ValueError("Beijing context fresh-confirmation boundary changed")
    expected = {
        "model_fit": ("2013-03-01T00:00:00", "2014-03-01T00:00:00"),
        "mechanism_fit": ("2014-03-01T00:00:00", "2014-09-01T00:00:00"),
        "mechanism_select": ("2014-09-01T00:00:00", "2015-03-01T00:00:00"),
        "consumed_audit": ("2015-03-01T00:00:00", "2016-03-01T00:00:00"),
        "fresh_evaluation": ("2016-03-01T00:00:00", "2017-03-01T00:00:00"),
    }
    if any(tuple(source.get(key, ())) != interval for key, interval in expected.items()):
        raise ValueError("Beijing context fresh-confirmation source split changed")
    return value


def _ranges(config: Mapping[str, object]) -> dict[str, tuple[datetime, datetime]]:
    source = config["source"]
    return {
        key: tuple(datetime.fromisoformat(str(value)) for value in source[key])  # type: ignore[index]
        for key in ("model_fit", "mechanism_fit", "fresh_evaluation")
    }  # type: ignore[return-value]


def _arm(action: str, decoder: str) -> str:
    return f"{action}__{decoder}"


def _fit_frozen(design, forecast, trigger, graph, ranges, config, parent):
    scale = float(config["parent"]["threshold_scale"])  # type: ignore[index]
    source = freeze_hybrid_actions(
        design, trigger, graph, *ranges["mechanism_fit"],
        policy="local_burst1", threshold_scale=scale,
    )
    fits = fit_context_feature_models(
        design, trigger, forecast, source,
        ridge=float(config["frozen_candidates"]["ridge"]),  # type: ignore[index]
    )
    calibrations = {
        group: fit_robust_wake_cutoff(
            design, trigger, fits[group].model, source, *ranges["mechanism_fit"],
            threshold_scale=scale, sensing_ratio_cap=0.85, block_steps=672,
            quantile_count=100,
        )[0] for group in CANDIDATE_ACTIONS
    }
    for group in CANDIDATE_ACTIONS:
        actual_model = {
            "included_features": list(fits[group].included_features),
            **_model_manifest(fits[group].model),
        }
        if (
            actual_model != parent["feature_models"][group]
            or _calibration_manifest(calibrations[group]) != parent["calibrations"][group]
        ):
            raise ValueError(f"fresh candidate no longer reproduces parent: {group}")
    return fits, calibrations


def _actions(trace, trigger, graph, fits, calibrations, start, stop, scale):
    fixed = freeze_hybrid_actions(
        trace, trigger, graph, start, stop,
        policy="local_burst1", threshold_scale=scale,
    )
    actions = {
        "periodic3_event_no_burst": freeze_periodic_event_actions(
            trace, trigger, start, stop, threshold_scale=scale,
        ),
        "local_burst1_fixed": fixed,
    }
    for group, action_name in CANDIDATE_ACTIONS.items():
        actions[action_name] = freeze_wake_value_actions(
            trace, trigger, fits[group].model, start, stop,
            threshold_scale=scale, wake_cutoff=calibrations[group].cutoff,
        )
    return actions


def _run_rows(trace, forecast, trigger, actions, config):
    condition = AccessCondition("dedicated", _loss(config))
    rows, daily = [], {}
    for seed_value in config["transport"]["transport_seeds"]:  # type: ignore[index]
        seed = int(seed_value)
        for action_name in ACTIONS:
            paired = []
            for decoder in DECODERS:
                kwargs = {
                    "transport_seed": seed,
                    "outcome_namespace": str(config["transport"]["outcome_namespace"]),  # type: ignore[index]
                }
                if action_name in CANDIDATE_ACTIONS.values():
                    row, days = run_wake_value_arm(
                        trace, forecast, trigger, actions[action_name], condition, decoder, **kwargs,
                    )
                else:
                    row, days = run_active_access_arm(
                        trace, forecast, trigger, actions[action_name], condition, decoder, **kwargs,
                    )
                arm = _arm(action_name, decoder)
                row.update({"range": "fresh_evaluation", "arm": arm, "transport_seed": seed})
                rows.append(row)
                daily[(seed, arm)] = days
                paired.append(row)
            for field in PAIR_FIELDS:
                if len({str(row[field]) for row in paired}) != 1:
                    raise AssertionError(f"fresh decoder changed paired field: {action_name}/{field}")
    if len(rows) != int(config["matrix"]["expected_rows"]):  # type: ignore[index]
        raise AssertionError("Beijing context fresh row count changed")
    return rows, daily


def _fresh_candidate_passes(check, comparison, config) -> bool:
    decision = config["decision"]
    return bool(
        check["retains_task_gain"] and check["reduces_sensing"]
        and check["aggregate_true_work_not_above_fixed_burst"]
        and check["every_seed_true_work_not_above_fixed_burst"]
        and int(comparison["positive_transport_seeds"])
        >= int(decision["minimum_positive_transport_seeds"])  # type: ignore[index]
        and float(comparison["paired_seed_bootstrap_95"][0]) > 0
        and float(comparison["paired_daily_bootstrap_95"][0]) > 0
        and int(comparison["positive_days"]) >= math.ceil(
            int(comparison["day_count"])
            * float(decision["minimum_positive_days_fraction"])  # type: ignore[index]
        )
    )


def _summarize(rows, daily, config):
    groups, day_groups = _groups(rows, daily)
    aggregates = {arm: _mean(values) for arm, values in groups.items()}
    checks, comparisons, reliability = {}, {}, {}
    for group_i, (group, action) in enumerate(CANDIDATE_ACTIONS.items()):
        checks[group], comparisons[group], reliability[group] = {}, {}, {}
        for decoder_i, decoder in enumerate(DECODERS):
            arm, fixed, no_burst = (
                _arm(action, decoder), _arm("local_burst1_fixed", decoder),
                _arm("periodic3_event_no_burst", decoder),
            )
            comparison = _comparison(
                groups[arm], groups[no_burst], day_groups[arm], day_groups[no_burst],
                2026091800 + group_i * 10 + decoder_i,
            )
            check = _candidate_check(
                aggregates[arm], aggregates[fixed], aggregates[no_burst], config,
            )
            check["aggregate_true_work_not_above_fixed_burst"] = all(
                float(aggregates[arm][field]) <= float(aggregates[fixed][field])
                for field in TRUE_WORK_FIELDS
            )
            candidate_by_seed = {int(row["transport_seed"]): row for row in groups[arm]}
            fixed_by_seed = {int(row["transport_seed"]): row for row in groups[fixed]}
            check["every_seed_true_work_not_above_fixed_burst"] = bool(
                set(candidate_by_seed) == set(fixed_by_seed)
                and all(
                    float(candidate_by_seed[seed][field]) <= float(fixed_by_seed[seed][field])
                    for seed in candidate_by_seed for field in TRUE_WORK_FIELDS
                )
            )
            check["fresh_confirmation"] = _fresh_candidate_passes(check, comparison, config)
            checks[group][decoder], comparisons[group][decoder] = check, comparison
            reliability[group][decoder] = {
                "candidate_mean_failed_frames": aggregates[arm]["failed_frames"],
                "fixed_mean_failed_frames": aggregates[fixed]["failed_frames"],
                "candidate_mean_failure_rate": aggregates[arm]["failed_frames"] / (
                    aggregates[arm]["measurement_frames_requested"]
                    + aggregates[arm]["status_frames_requested"]
                ),
                "fixed_mean_failure_rate": aggregates[fixed]["failed_frames"] / (
                    aggregates[fixed]["measurement_frames_requested"]
                    + aggregates[fixed]["status_frames_requested"]
                ),
                "used_as_work_gate": False,
            }
    portable_vs_calendar = {
        decoder: _comparison(
            groups[_arm("portable_local_state_wake", decoder)],
            groups[_arm("portable_plus_calendar_wake", decoder)],
            day_groups[_arm("portable_local_state_wake", decoder)],
            day_groups[_arm("portable_plus_calendar_wake", decoder)],
            2026091900 + decoder_i,
        ) for decoder_i, decoder in enumerate(DECODERS)
    }
    return aggregates, comparisons, checks, reliability, portable_vs_calendar


def run_context_fresh_confirmation(
    design_trace: BeijingPM25Trace, fresh_trace: BeijingPM25Trace,
    config: Mapping[str, object], parent: Mapping[str, object],
) -> dict[str, object]:
    if parent.get("decision") != config["parent"]["raw_decision"]:  # type: ignore[index]
        raise ValueError("Beijing context fresh parent changed")
    ranges = _ranges(config)
    forecast = fit_model(design_trace, ranges["model_fit"][1], config)
    quantum = float(config["task"]["pm25_quantum_ug_m3"])  # type: ignore[index]
    design, fresh = normalized(design_trace, forecast, quantum), normalized(fresh_trace, forecast, quantum)
    trigger = fit_shared_trigger(
        design, *ranges["model_fit"], *ranges["mechanism_fit"],
        ridge=float(config["model"]["ridge"]),  # type: ignore[index]
    )
    graph = fit_residual_sensing_graph(
        design, forecast, *ranges["mechanism_fit"], neighborhood_size=6, sentinel_count=3,
    )
    if graph.sha256 != config["parent"]["sensing_graph_sha256"]:  # type: ignore[index]
        raise ValueError("Beijing context fresh sensing graph changed")
    fits, calibrations = _fit_frozen(design, forecast, trigger, graph, ranges, config, parent)
    scale = float(config["parent"]["threshold_scale"])  # type: ignore[index]
    actions = _actions(
        fresh, trigger, graph, fits, calibrations, *ranges["fresh_evaluation"], scale,
    )
    rows, daily = _run_rows(fresh, forecast, trigger, actions, config)
    aggregates, comparisons, checks, reliability, pareto = _summarize(rows, daily, config)
    confirmed = [
        group for group in CANDIDATE_ACTIONS
        if all(bool(checks[group][decoder]["fresh_confirmation"]) for decoder in DECODERS)
    ]
    decision = {
        ("portable_local_state", "portable_plus_calendar"):
        "BEIJING_PORTABLE_AND_CALENDAR_CONTEXT_FRESH_CONFIRMED",
        ("portable_local_state",): "BEIJING_PORTABLE_CONTEXT_FRESH_CONFIRMED",
        ("portable_plus_calendar",): "BEIJING_CALENDAR_CONTEXT_FRESH_CONFIRMED_ONLY",
        (): "STOP_BEIJING_CONTEXT_FRESH_CONFIRMATION",
    }[tuple(confirmed)]
    return {
        "schema": "autorole.beijing_pm25_context_fresh_confirmation.result.v1",
        "decision": decision, "confirmed_candidates": confirmed,
        "threshold_scale": scale, "sensing_graph_sha256": graph.sha256,
        "candidate_models": {
            group: {"included_features": list(fits[group].included_features), **_model_manifest(fits[group].model)}
            for group in CANDIDATE_ACTIONS
        },
        "calibrations": {
            group: _calibration_manifest(calibrations[group]) for group in CANDIDATE_ACTIONS
        },
        "rows": rows, "aggregates": aggregates, "comparisons": comparisons,
        "checks": checks, "reliability": reliability,
        "portable_vs_calendar": pareto,
        "boundaries": {
            "fresh_evaluation_opened": True, "fresh_fit_or_recalibration": False,
            "post_fresh_arm_selection": False, "failed_frames_used_as_work": False,
            "naive_silence_exact_mmse": False, "aggregate_iid_direct_star": True,
            "native_radio_or_energy": False, "role_or_collaboration": False,
        },
    }


__all__ = [
    "ACTIONS", "CANDIDATE_ACTIONS", "DEFAULT_CONFIG", "TRUE_WORK_FIELDS",
    "_fresh_candidate_passes", "load_context_fresh_config", "run_context_fresh_confirmation",
]

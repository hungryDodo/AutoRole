"""Eight-seed and consumed-audit replication of Beijing task-value wakes."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Mapping, Sequence

import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace
from autorole.data.beijing_pm25_access import fit_shared_trigger
from autorole.data.beijing_pm25_active_access import AccessCondition, run_active_access_arm
from autorole.data.beijing_pm25_active_access_factorial import (
    _comparison, _groups, _loss, _mean,
)
from autorole.data.beijing_pm25_hybrid_attribution import freeze_periodic_event_actions
from autorole.data.beijing_pm25_hybrid_sampling import (
    fit_residual_sensing_graph, freeze_hybrid_actions,
)
from autorole.data.beijing_pm25_persistence_hazard_experiment import _candidate_check
from autorole.data.beijing_pm25_state_space import fit_model, normalized
from autorole.data.beijing_pm25_task_value_trigger import (
    AGE_CAP, CALIBRATION_BLOCK_STEPS, MODEL_MODES, RUN_CAP,
    fit_robust_wake_cutoff, fit_wake_value_model, freeze_wake_value_actions,
    run_wake_value_arm,
)
from autorole.data.beijing_pm25_task_value_trigger_experiment import (
    _calibration_manifest, _model_manifest,
)


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_task_value_replication.yaml")
EXPECTED_SEEDS = tuple(range(2026090501, 2026090509))
RANGES = ("mechanism_select", "consumed_audit")
ACTIONS = (
    "periodic3_event_no_burst", "local_burst1_fixed",
    "contextual_report_wake", "task_value_weighted_wake",
)
DECODERS = ("received_only", "naive_silence")
CANDIDATES = ("contextual_report_wake", "task_value_weighted_wake")
WORK_FIELDS = (
    "measurement_frames_requested", "status_frames_requested", "measurement_tx_attempts",
    "status_tx_attempts", "retry_attempts", "failed_frames", "total_tx_bytes",
    "total_rx_bytes", "total_listener_slot_node_units", "maximum_endpoint_tx_bytes",
    "maximum_endpoint_rx_bytes",
)
PAIR_FIELDS = (
    "action_sha256", "transport_sha256", "sensing_attempts", "successful_senses",
    *WORK_FIELDS,
)


def load_task_value_replication_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    parent, source, task = value.get("parent", {}), value.get("source", {}), value.get("task", {})
    model, wake = value.get("model", {}), value.get("wake_models", {})
    calibration, matrix = value.get("calibration", {}), value.get("matrix", {})
    transport, decision, limits = (
        value.get("transport", {}), value.get("decision", {}), value.get("limits", {}),
    )
    if (
        value.get("schema") != "autorole.beijing_pm25_task_value_replication"
        or value.get("schema_version") != 1
        or value.get("id") != "beijing_pm25_task_value_replication_v1"
        or value.get("output_json")
        != "outputs/p1r_beijing/beijing_pm25_task_value_replication_v1.json"
        or parent.get("result")
        != "outputs/p1r_beijing/beijing_pm25_task_value_trigger_v1.json"
        or parent.get("sha256")
        != "a940fdb1ab5ea89664061b6c0dea32d9731c895fef68cca0a0e132ca44aad0f7"
        or parent.get("decision") != "BEIJING_TASK_VALUE_TRIGGER_EXPAND"
        or parent.get("selected_candidate") != "task_value_weighted_wake"
        or float(parent.get("threshold_scale", -1)) != 0.3631426426418069
        or parent.get("sensing_graph_sha256")
        != "444c6bf13c40e95caa893a65e1e540f92e02dfb36d9010c3afec845a825e6247"
        or parent.get("contextual_model_sha256")
        != "74fe0e0be3cec8220ccc649c6f3af16a55f6af5cd73f00b951200b5a35b4110d"
        or parent.get("task_value_model_sha256")
        != "a90aba474eb7208a2195fbe2ede191efbf6fb532482a79419814758764c6895e"
        or float(parent.get("contextual_cutoff", -1)) != 0.3962204610626899
        or float(parent.get("task_value_cutoff", -1)) != 0.5817915310269165
        or source.get("dataset_id") != "beijing_air_quality"
        or source.get("archive_relative_to_data_root")
        != "beijing_air_quality/_downloads/beijing+multi+site+air+quality+data.zip"
        or source.get("consumed_audit_reopened") is not True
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
        or wake.get("task_value_label")
        != "reliable_full_decoder_leave_one_report_out_next_target_sse_reduction"
        or wake.get("task_value_positive_weight")
        != "one_plus_nonnegative_value_over_positive_median_capped_at_10"
        or wake.get("selection_or_audit_refit") is not False
        or float(calibration.get("sensing_ratio_cap_per_block", -1)) != 0.85
        or int(calibration.get("block_steps", -1)) != CALIBRATION_BLOCK_STEPS
        or int(calibration.get("candidate_score_quantiles", -1)) != 100
        or tuple(calibration.get("quantile_interval", ())) != (0.05, 0.99)
        or calibration.get("include_no_wake_cutoff") is not True
        or calibration.get("selection_or_audit_recalibration") is not False
        or tuple(matrix.get("ranges", ())) != RANGES
        or tuple(matrix.get("action_families", ())) != ACTIONS
        or tuple(matrix.get("decoders", ())) != DECODERS
        or int(matrix.get("expected_rows_per_range", -1)) != 64
        or int(matrix.get("expected_rows_total", -1)) != 128
        or tuple(transport.get("transport_seeds", ())) != EXPECTED_SEEDS
        or transport.get("outcome_namespace") != "beijing_pm25_task_value_trigger_v1"
        or transport.get("reuse_parent_semantic_outcomes") is not True
        or transport.get("evidence_class") != "aggregate_iid_direct_star_not_native_radio"
        or float(transport.get("attempt_success_probability", -1)) != 0.9
        or int(transport.get("maximum_retries", -1)) != 1
        or tuple(int(transport.get(key, -1)) for key in (
            "frame_overhead_bytes", "measurement_payload_bytes",
            "status_payload_bytes", "ack_frame_bytes",
        )) != (9, 2, 1, 4)
        or decision.get("primary_candidate") != "task_value_weighted_wake"
        or decision.get("fixed_ablation") != "contextual_report_wake"
        or float(decision.get("minimum_fraction_of_fixed_burst_gain", -1)) != 0.8
        or float(decision.get("maximum_sensing_ratio_to_fixed_burst", -1)) != 0.85
        or int(decision.get("minimum_positive_transport_seeds", -1)) != 6
        or float(decision.get("minimum_positive_days_fraction", -1))
        != 0.6666666666666666
        or decision.get("require_seed_and_daily_bootstrap_lower_above_zero") is not True
        or decision.get("require_all_communication_axes_not_above_fixed_burst") is not True
        or decision.get("require_every_seed_work_not_above_fixed_burst") is not True
        or decision.get("require_both_decoders_and_both_ranges") is not True
        or decision.get("contextual_fallback_predeclared") is not True
        or limits.get("mechanism_select_and_already_consumed_audit_only") is not True
        or limits.get("no_fresh_year_reopen") is not True
        or limits.get("no_selection_audit_fit_or_cutoff_recalibration") is not True
        or limits.get(
            "no_native_radio_airtime_energy_role_collaboration_learner_firmware_hardware_deployment_or_ui_claim"
        ) is not True
    ):
        raise ValueError("Beijing task-value replication boundary changed")
    expected = {
        "model_fit": ("2013-03-01T00:00:00", "2014-03-01T00:00:00"),
        "mechanism_fit": ("2014-03-01T00:00:00", "2014-09-01T00:00:00"),
        "mechanism_select": ("2014-09-01T00:00:00", "2015-03-01T00:00:00"),
        "consumed_audit": ("2015-03-01T00:00:00", "2016-03-01T00:00:00"),
        "fresh_evaluation": ("2016-03-01T00:00:00", "2017-03-01T00:00:00"),
    }
    if any(tuple(source.get(key, ())) != interval for key, interval in expected.items()):
        raise ValueError("Beijing task-value replication source split changed")
    return value


def _ranges(config: Mapping[str, object]) -> dict[str, tuple[datetime, datetime]]:
    source = config["source"]
    return {
        key: tuple(datetime.fromisoformat(str(value)) for value in source[key])  # type: ignore[index]
        for key in ("model_fit", "mechanism_fit", *RANGES)
    }  # type: ignore[return-value]


def _arm(action: str, decoder: str) -> str:
    return f"{action}__{decoder}"


def _fit_frozen(design, forecast, trigger, graph, ranges, config, parent):
    scale = float(config["parent"]["threshold_scale"])  # type: ignore[index]
    fit_fixed = freeze_hybrid_actions(
        design, trigger, graph, *ranges["mechanism_fit"],
        policy="local_burst1", threshold_scale=scale,
    )
    models = {
        mode: fit_wake_value_model(
            design, trigger, forecast, fit_fixed, mode=mode,
            ridge=float(config["wake_models"]["ridge"]),  # type: ignore[index]
        ) for mode in MODEL_MODES
    }
    calibrations = {
        mode: fit_robust_wake_cutoff(
            design, trigger, models[mode], fit_fixed, *ranges["mechanism_fit"],
            threshold_scale=scale,
            sensing_ratio_cap=float(config["calibration"]["sensing_ratio_cap_per_block"]),  # type: ignore[index]
            block_steps=int(config["calibration"]["block_steps"]),  # type: ignore[index]
            quantile_count=int(config["calibration"]["candidate_score_quantiles"]),  # type: ignore[index]
        )[0] for mode in MODEL_MODES
    }
    manifests = {mode: _model_manifest(value) for mode, value in models.items()}
    calibration_manifests = {
        mode: _calibration_manifest(value) for mode, value in calibrations.items()
    }
    if manifests != parent.get("wake_models") or calibration_manifests != parent.get("calibrations"):
        raise ValueError("Beijing wake model or cutoff no longer reproduces the frozen parent")
    return models, calibrations


def _actions(trace, trigger, graph, models, calibrations, start, stop, scale):
    fixed = freeze_hybrid_actions(
        trace, trigger, graph, start, stop,
        policy="local_burst1", threshold_scale=scale,
    )
    return {
        "periodic3_event_no_burst": freeze_periodic_event_actions(
            trace, trigger, start, stop, threshold_scale=scale,
        ),
        "local_burst1_fixed": fixed,
        "contextual_report_wake": freeze_wake_value_actions(
            trace, trigger, models["contextual_report"], start, stop,
            threshold_scale=scale, wake_cutoff=calibrations["contextual_report"].cutoff,
        ),
        "task_value_weighted_wake": freeze_wake_value_actions(
            trace, trigger, models["task_value_weighted"], start, stop,
            threshold_scale=scale, wake_cutoff=calibrations["task_value_weighted"].cutoff,
        ),
    }


def _run_rows(trace, forecast, trigger, actions, config, range_name):
    condition = AccessCondition("dedicated", _loss(config))
    rows, daily = [], {}
    for seed_value in config["transport"]["transport_seeds"]:  # type: ignore[index]
        seed = int(seed_value)
        for action_name in ACTIONS:
            paired = []
            for decoder in DECODERS:
                action = actions[action_name]
                kwargs = {
                    "transport_seed": seed,
                    "outcome_namespace": str(config["transport"]["outcome_namespace"]),  # type: ignore[index]
                }
                if action_name in CANDIDATES:
                    row, days = run_wake_value_arm(
                        trace, forecast, trigger, action, condition, decoder, **kwargs,
                    )
                else:
                    row, days = run_active_access_arm(
                        trace, forecast, trigger, action, condition, decoder, **kwargs,
                    )
                arm = _arm(action_name, decoder)
                row.update({"range": range_name, "arm": arm, "transport_seed": seed})
                rows.append(row)
                daily[(seed, arm)] = days
                paired.append(row)
            for field in PAIR_FIELDS:
                if len({str(row[field]) for row in paired}) != 1:
                    raise AssertionError(f"decoder changed paired field: {range_name}/{action_name}/{field}")
    if len(rows) != int(config["matrix"]["expected_rows_per_range"]):  # type: ignore[index]
        raise AssertionError("Beijing task-value replication row count changed")
    return rows, daily


def _candidate_passes(check, comparison, config) -> bool:
    decision = config["decision"]
    return bool(
        check["retains_task_gain"] and check["reduces_sensing"]
        and check["work_not_above_fixed_burst"]
        and check["every_seed_work_not_above_fixed_burst"]
        and int(comparison["positive_transport_seeds"])
        >= int(decision["minimum_positive_transport_seeds"])  # type: ignore[index]
        and float(comparison["paired_seed_bootstrap_95"][0]) > 0
        and float(comparison["paired_daily_bootstrap_95"][0]) > 0
        and int(comparison["positive_days"]) >= math.ceil(
            int(comparison["day_count"])
            * float(decision["minimum_positive_days_fraction"])  # type: ignore[index]
        )
    )


def _summarize(rows, daily, config, seed_offset):
    groups, day_groups = _groups(rows, daily)
    aggregates = {arm: _mean(values) for arm, values in groups.items()}
    checks, comparisons = {}, {}
    for candidate_i, candidate in enumerate(CANDIDATES):
        checks[candidate], comparisons[candidate] = {}, {}
        for decoder_i, decoder in enumerate(DECODERS):
            arm, fixed, no_burst = (
                _arm(candidate, decoder), _arm("local_burst1_fixed", decoder),
                _arm("periodic3_event_no_burst", decoder),
            )
            comparison = _comparison(
                groups[arm], groups[no_burst], day_groups[arm], day_groups[no_burst],
                seed_offset + candidate_i * 10 + decoder_i,
            )
            gain_check = _candidate_check(
                aggregates[arm], aggregates[fixed], aggregates[no_burst], config,
            )
            candidate_by_seed = {int(row["transport_seed"]): row for row in groups[arm]}
            fixed_by_seed = {int(row["transport_seed"]): row for row in groups[fixed]}
            gain_check["every_seed_work_not_above_fixed_burst"] = bool(
                set(candidate_by_seed) == set(fixed_by_seed)
                and all(
                    float(candidate_by_seed[seed][field]) <= float(fixed_by_seed[seed][field])
                    for seed in candidate_by_seed for field in WORK_FIELDS
                )
            )
            gain_check["paired_replication"] = _candidate_passes(
                gain_check, comparison, config,
            )
            checks[candidate][decoder] = gain_check
            comparisons[candidate][decoder] = comparison
    task_vs_context = {
        decoder: _comparison(
            groups[_arm("task_value_weighted_wake", decoder)],
            groups[_arm("contextual_report_wake", decoder)],
            day_groups[_arm("task_value_weighted_wake", decoder)],
            day_groups[_arm("contextual_report_wake", decoder)],
            seed_offset + 100 + decoder_i,
        ) for decoder_i, decoder in enumerate(DECODERS)
    }
    return aggregates, comparisons, checks, task_vs_context


def _verify_parent_overlap(rows: Sequence[Mapping[str, object]], parent) -> None:
    expected = {
        (str(row["arm"]), int(row["transport_seed"])): row
        for row in parent["rows"] if not str(row["arm"]).startswith("future_next_report_oracle")
    }
    actual = {(str(row["arm"]), int(row["transport_seed"])): row for row in rows}
    if set(expected) != set(actual) & set(expected):
        raise AssertionError("parent two-seed arm roster changed")
    for key, old in expected.items():
        new = actual[key]
        if any(new.get(field) != value for field, value in old.items()):
            raise AssertionError(f"parent two-seed result no longer reproduces: {key}")


def run_task_value_replication(
    design_trace: BeijingPM25Trace, audit_trace: BeijingPM25Trace,
    config: Mapping[str, object], parent: Mapping[str, object],
) -> dict[str, object]:
    if (
        parent.get("decision") != config["parent"]["decision"]  # type: ignore[index]
        or parent.get("selected_candidate") != config["parent"]["selected_candidate"]  # type: ignore[index]
    ):
        raise ValueError("Beijing task-value replication parent changed")
    ranges = _ranges(config)
    forecast = fit_model(design_trace, ranges["model_fit"][1], config)
    quantum = float(config["task"]["pm25_quantum_ug_m3"])  # type: ignore[index]
    design, audit = normalized(design_trace, forecast, quantum), normalized(audit_trace, forecast, quantum)
    trigger = fit_shared_trigger(
        design, *ranges["model_fit"], *ranges["mechanism_fit"],
        ridge=float(config["model"]["ridge"]),  # type: ignore[index]
    )
    graph = fit_residual_sensing_graph(
        design, forecast, *ranges["mechanism_fit"], neighborhood_size=6, sentinel_count=3,
    )
    if graph.sha256 != config["parent"]["sensing_graph_sha256"]:  # type: ignore[index]
        raise ValueError("Beijing task-value replication sensing graph changed")
    models, calibrations = _fit_frozen(
        design, forecast, trigger, graph, ranges, config, parent,
    )
    scale = float(config["parent"]["threshold_scale"])  # type: ignore[index]
    selection_actions = _actions(
        design, trigger, graph, models, calibrations, *ranges["mechanism_select"], scale,
    )
    selection_rows, selection_daily = _run_rows(
        design, forecast, trigger, selection_actions, config, "mechanism_select",
    )
    _verify_parent_overlap(selection_rows, parent)
    audit_actions = _actions(
        audit, trigger, graph, models, calibrations, *ranges["consumed_audit"], scale,
    )
    audit_rows, audit_daily = _run_rows(
        audit, forecast, trigger, audit_actions, config, "consumed_audit",
    )
    selection = _summarize(selection_rows, selection_daily, config, 2026091400)
    audit_summary = _summarize(audit_rows, audit_daily, config, 2026091500)
    selection_aggregates, selection_comparisons, selection_checks, selection_ablation = selection
    audit_aggregates, audit_comparisons, audit_checks, audit_ablation = audit_summary
    def replicated(candidate: str) -> bool:
        return all(
            bool(summary[candidate][decoder]["paired_replication"])
            for summary in (selection_checks, audit_checks) for decoder in DECODERS
        )
    task_replicated = replicated("task_value_weighted_wake")
    context_replicated = replicated("contextual_report_wake")
    selected = (
        "task_value_weighted_wake" if task_replicated
        else "contextual_report_wake" if context_replicated else None
    )
    decision = (
        "BEIJING_TASK_VALUE_TRIGGER_REPLICATED" if task_replicated
        else "BEIJING_CONTEXTUAL_WAKE_REPLICATED" if context_replicated
        else "STOP_BEIJING_TASK_VALUE_REPLICATION"
    )
    weighting_stably_improves_context = all(
        float(comparison[decoder]["mean_full_field_mse_gain"]) > 0
        and float(comparison[decoder]["paired_seed_bootstrap_95"][0]) > 0
        and float(comparison[decoder]["paired_daily_bootstrap_95"][0]) > 0
        for comparison in (selection_ablation, audit_ablation) for decoder in DECODERS
    )
    return {
        "schema": "autorole.beijing_pm25_task_value_replication.result.v1",
        "decision": decision, "selected_candidate": selected,
        "threshold_scale": scale, "sensing_graph_sha256": graph.sha256,
        "wake_models": {mode: _model_manifest(value) for mode, value in models.items()},
        "calibrations": {
            mode: _calibration_manifest(value) for mode, value in calibrations.items()
        },
        "parent_two_seed_overlap_verified": True,
        "selection_rows": selection_rows,
        "selection_aggregates": selection_aggregates,
        "selection_comparisons": selection_comparisons,
        "selection_checks": selection_checks,
        "selection_task_vs_context": selection_ablation,
        "audit_rows": audit_rows,
        "audit_aggregates": audit_aggregates,
        "audit_comparisons": audit_comparisons,
        "audit_checks": audit_checks,
        "audit_task_vs_context": audit_ablation,
        "root_cause": {
            "task_value_candidate_replicated": task_replicated,
            "context_candidate_replicated": context_replicated,
            "task_value_weighting_stably_improves_context": weighting_stably_improves_context,
        },
        "boundaries": {
            "consumed_audit_reopened": True, "fresh_year_reopened": False,
            "selection_or_audit_refit_or_recalibration": False,
            "aggregate_iid_direct_star": True, "native_radio_or_energy": False,
            "role_or_collaboration": False,
        },
    }


__all__ = [
    "ACTIONS", "CANDIDATES", "DECODERS", "DEFAULT_CONFIG", "EXPECTED_SEEDS", "RANGES",
    "_candidate_passes", "load_task_value_replication_config", "run_task_value_replication",
]

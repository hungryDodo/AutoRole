"""Consumed-only Beijing contextual feature-group attribution."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace
from autorole.data.beijing_pm25_access import fit_shared_trigger
from autorole.data.beijing_pm25_active_access import AccessCondition, run_active_access_arm
from autorole.data.beijing_pm25_active_access_factorial import _comparison, _groups, _loss, _mean
from autorole.data.beijing_pm25_context_features import FEATURE_GROUPS, fit_context_feature_models
from autorole.data.beijing_pm25_hybrid_attribution import freeze_periodic_event_actions
from autorole.data.beijing_pm25_hybrid_sampling import (
    fit_residual_sensing_graph, freeze_hybrid_actions,
)
from autorole.data.beijing_pm25_persistence_hazard_experiment import _candidate_check
from autorole.data.beijing_pm25_state_space import fit_model, normalized
from autorole.data.beijing_pm25_task_value_replication import (
    DECODERS, EXPECTED_SEEDS, PAIR_FIELDS, RANGES, WORK_FIELDS, _candidate_passes,
)
from autorole.data.beijing_pm25_task_value_trigger import (
    CALIBRATION_BLOCK_STEPS, fit_robust_wake_cutoff, freeze_wake_value_actions,
    run_wake_value_arm,
)
from autorole.data.beijing_pm25_task_value_trigger_experiment import (
    _calibration_manifest, _model_manifest,
)


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_context_feature_attribution.yaml")
GROUP_ACTIONS = {
    "portable_local_state": "portable_local_state_wake",
    "portable_plus_calendar": "portable_plus_calendar_wake",
    "portable_plus_station": "portable_plus_station_wake",
    "full_context": "contextual_report_wake",
}
ACTIONS = (
    "periodic3_event_no_burst", "local_burst1_fixed", *GROUP_ACTIONS.values(),
)


def load_context_feature_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    parent, source, task = value.get("parent", {}), value.get("source", {}), value.get("task", {})
    model, feature = value.get("model", {}), value.get("feature_attribution", {})
    calibration, matrix = value.get("calibration", {}), value.get("matrix", {})
    transport, decision, limits = (
        value.get("transport", {}), value.get("decision", {}), value.get("limits", {}),
    )
    if (
        value.get("schema") != "autorole.beijing_pm25_context_feature_attribution"
        or value.get("schema_version") != 1
        or value.get("id") != "beijing_pm25_context_feature_attribution_v1"
        or value.get("output_json")
        != "outputs/p1r_beijing/beijing_pm25_context_feature_attribution_v1.json"
        or parent.get("result")
        != "outputs/p1r_beijing/beijing_pm25_task_value_replication_v1.json"
        or parent.get("sha256")
        != "635412fecbfe6fbe5b0df4189efb88aaf96ce093e571db87290f07b614da9ab7"
        or parent.get("decision") != "BEIJING_TASK_VALUE_TRIGGER_REPLICATED"
        or float(parent.get("threshold_scale", -1)) != 0.3631426426418069
        or parent.get("sensing_graph_sha256")
        != "444c6bf13c40e95caa893a65e1e540f92e02dfb36d9010c3afec845a825e6247"
        or parent.get("full_context_model_sha256")
        != "74fe0e0be3cec8220ccc649c6f3af16a55f6af5cd73f00b951200b5a35b4110d"
        or float(parent.get("full_context_cutoff", -1)) != 0.3962204610626899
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
        or feature.get("fit_range") != "mechanism_fit"
        or feature.get("source_policy") != "local_burst1"
        or float(feature.get("ridge", -1)) != 0.05
        or tuple(feature.get("groups", ())) != FEATURE_GROUPS
        or tuple(feature.get("portable_local_state", ())) != (
            "log_event_severity", "signed_sqrt_event_severity", "prior_report_run",
            "intervening_nonreport_age", "current_normalized_pm25",
            "last_reported_normalized_pm25",
        )
        or tuple(feature.get("calendar", ()))
        != ("hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos")
        or feature.get("station_identity") != "station_0_to_10_one_hot"
        or feature.get("selection_or_audit_fit") is not False
        or float(calibration.get("sensing_ratio_cap_per_block", -1)) != 0.85
        or int(calibration.get("block_steps", -1)) != CALIBRATION_BLOCK_STEPS
        or int(calibration.get("candidate_score_quantiles", -1)) != 100
        or calibration.get("selection_or_audit_recalibration") is not False
        or tuple(matrix.get("ranges", ())) != RANGES
        or tuple(matrix.get("action_families", ())) != ACTIONS
        or tuple(matrix.get("decoders", ())) != DECODERS
        or int(matrix.get("expected_rows_per_range", -1)) != 96
        or int(matrix.get("expected_rows_total", -1)) != 192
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
        or tuple(decision.get("feature_group_preference", ())) != FEATURE_GROUPS
        or float(decision.get("minimum_fraction_of_fixed_burst_gain", -1)) != 0.8
        or float(decision.get("maximum_sensing_ratio_to_fixed_burst", -1)) != 0.85
        or int(decision.get("minimum_positive_transport_seeds", -1)) != 6
        or float(decision.get("minimum_positive_days_fraction", -1))
        != 0.6666666666666666
        or decision.get("require_seed_and_daily_bootstrap_lower_above_zero") is not True
        or decision.get("require_every_seed_work_not_above_fixed_burst") is not True
        or decision.get("require_both_decoders_and_both_ranges") is not True
        or limits.get("mechanism_select_and_already_consumed_audit_only") is not True
        or limits.get("no_fresh_year_reopen") is not True
        or limits.get("no_new_task_value_model_or_threshold_sweep") is not True
        or limits.get("naive_silence_is_approximate_not_exact_mmse") is not True
        or limits.get(
            "no_native_radio_airtime_energy_role_collaboration_learner_firmware_hardware_deployment_or_ui_claim"
        ) is not True
    ):
        raise ValueError("Beijing context feature-attribution boundary changed")
    expected = {
        "model_fit": ("2013-03-01T00:00:00", "2014-03-01T00:00:00"),
        "mechanism_fit": ("2014-03-01T00:00:00", "2014-09-01T00:00:00"),
        "mechanism_select": ("2014-09-01T00:00:00", "2015-03-01T00:00:00"),
        "consumed_audit": ("2015-03-01T00:00:00", "2016-03-01T00:00:00"),
        "fresh_evaluation": ("2016-03-01T00:00:00", "2017-03-01T00:00:00"),
    }
    if any(tuple(source.get(key, ())) != interval for key, interval in expected.items()):
        raise ValueError("Beijing context feature-attribution source split changed")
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
    source = freeze_hybrid_actions(
        design, trigger, graph, *ranges["mechanism_fit"],
        policy="local_burst1", threshold_scale=scale,
    )
    fits = fit_context_feature_models(
        design, trigger, forecast, source,
        ridge=float(config["feature_attribution"]["ridge"]),  # type: ignore[index]
    )
    calibrations = {
        group: fit_robust_wake_cutoff(
            design, trigger, fit.model, source, *ranges["mechanism_fit"],
            threshold_scale=scale,
            sensing_ratio_cap=float(config["calibration"]["sensing_ratio_cap_per_block"]),  # type: ignore[index]
            block_steps=int(config["calibration"]["block_steps"]),  # type: ignore[index]
            quantile_count=int(config["calibration"]["candidate_score_quantiles"]),  # type: ignore[index]
        )[0] for group, fit in fits.items()
    }
    if (
        _model_manifest(fits["full_context"].model)
        != parent["wake_models"]["contextual_report"]
        or _calibration_manifest(calibrations["full_context"])
        != parent["calibrations"]["contextual_report"]
    ):
        raise ValueError("full-context model no longer reproduces parent")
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
    for group, action_name in GROUP_ACTIONS.items():
        actions[action_name] = freeze_wake_value_actions(
            trace, trigger, fits[group].model, start, stop,
            threshold_scale=scale, wake_cutoff=calibrations[group].cutoff,
        )
    return actions


def _run_rows(trace, forecast, trigger, actions, config, range_name):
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
                if action_name in GROUP_ACTIONS.values():
                    row, days = run_wake_value_arm(
                        trace, forecast, trigger, actions[action_name], condition, decoder, **kwargs,
                    )
                else:
                    row, days = run_active_access_arm(
                        trace, forecast, trigger, actions[action_name], condition, decoder, **kwargs,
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
        raise AssertionError("Beijing context feature-attribution row count changed")
    return rows, daily


def _summarize(rows, daily, config, seed_offset):
    groups, day_groups = _groups(rows, daily)
    aggregates = {arm: _mean(values) for arm, values in groups.items()}
    checks, comparisons = {}, {}
    for group_i, (group, action) in enumerate(GROUP_ACTIONS.items()):
        checks[group], comparisons[group] = {}, {}
        for decoder_i, decoder in enumerate(DECODERS):
            arm, fixed, no_burst = (
                _arm(action, decoder), _arm("local_burst1_fixed", decoder),
                _arm("periodic3_event_no_burst", decoder),
            )
            comparison = _comparison(
                groups[arm], groups[no_burst], day_groups[arm], day_groups[no_burst],
                seed_offset + group_i * 10 + decoder_i,
            )
            check = _candidate_check(
                aggregates[arm], aggregates[fixed], aggregates[no_burst], config,
            )
            candidate_by_seed = {int(row["transport_seed"]): row for row in groups[arm]}
            fixed_by_seed = {int(row["transport_seed"]): row for row in groups[fixed]}
            check["every_seed_work_not_above_fixed_burst"] = bool(
                set(candidate_by_seed) == set(fixed_by_seed)
                and all(
                    float(candidate_by_seed[seed][field]) <= float(fixed_by_seed[seed][field])
                    for seed in candidate_by_seed for field in WORK_FIELDS
                )
            )
            check["paired_replication"] = _candidate_passes(check, comparison, config)
            checks[group][decoder], comparisons[group][decoder] = check, comparison
    full_vs_group = {
        group: {
            decoder: _comparison(
                groups[_arm(GROUP_ACTIONS["full_context"], decoder)],
                groups[_arm(action, decoder)],
                day_groups[_arm(GROUP_ACTIONS["full_context"], decoder)],
                day_groups[_arm(action, decoder)], seed_offset + 100 + group_i * 10 + decoder_i,
            ) for decoder_i, decoder in enumerate(DECODERS)
        } for group_i, (group, action) in enumerate(GROUP_ACTIONS.items())
        if group != "full_context"
    }
    return aggregates, comparisons, checks, full_vs_group


def _verify_parent_overlap(rows: Sequence[Mapping[str, object]], parent) -> None:
    shared = {"periodic3_event_no_burst", "local_burst1_fixed", "contextual_report_wake"}
    expected = {
        (str(row["range"]), str(row["arm"]), int(row["transport_seed"])): row
        for row in (*parent["selection_rows"], *parent["audit_rows"])
        if str(row["arm"]).rsplit("__", 1)[0] in shared
    }
    actual = {
        (str(row["range"]), str(row["arm"]), int(row["transport_seed"])): row for row in rows
    }
    if not expected or not set(expected) <= set(actual):
        raise AssertionError("context feature parent overlap roster changed")
    for key, old in expected.items():
        if any(actual[key].get(field) != value for field, value in old.items()):
            raise AssertionError(f"context feature parent result no longer reproduces: {key}")


def _select_group(selection_checks, audit_checks) -> str | None:
    for group in FEATURE_GROUPS:
        if all(
            bool(checks[group][decoder]["paired_replication"])
            for checks in (selection_checks, audit_checks) for decoder in DECODERS
        ):
            return group
    return None


def run_context_feature_experiment(
    design_trace: BeijingPM25Trace, audit_trace: BeijingPM25Trace,
    config: Mapping[str, object], parent: Mapping[str, object],
) -> dict[str, object]:
    if parent.get("decision") != config["parent"]["decision"]:  # type: ignore[index]
        raise ValueError("Beijing context feature-attribution parent changed")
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
        raise ValueError("Beijing context feature-attribution sensing graph changed")
    fits, calibrations = _fit_frozen(design, forecast, trigger, graph, ranges, config, parent)
    scale = float(config["parent"]["threshold_scale"])  # type: ignore[index]
    selection_rows, selection_daily = _run_rows(
        design, forecast, trigger,
        _actions(design, trigger, graph, fits, calibrations, *ranges["mechanism_select"], scale),
        config, "mechanism_select",
    )
    audit_rows, audit_daily = _run_rows(
        audit, forecast, trigger,
        _actions(audit, trigger, graph, fits, calibrations, *ranges["consumed_audit"], scale),
        config, "consumed_audit",
    )
    _verify_parent_overlap((*selection_rows, *audit_rows), parent)
    selection = _summarize(selection_rows, selection_daily, config, 2026091600)
    audit_summary = _summarize(audit_rows, audit_daily, config, 2026091700)
    selected = _select_group(selection[2], audit_summary[2])
    decisions = {
        "portable_local_state": "BEIJING_PORTABLE_CONTEXT_TRIGGER_SUPPORTED",
        "portable_plus_calendar": "BEIJING_CALENDAR_CONTEXT_TRIGGER_ONLY",
        "portable_plus_station": "BEIJING_STATION_CONTEXT_TRIGGER_ONLY",
        "full_context": "BEIJING_FULL_CONTEXT_TRIGGER_ONLY",
    }
    return {
        "schema": "autorole.beijing_pm25_context_feature_attribution.result.v1",
        "decision": decisions.get(selected, "STOP_BEIJING_CONTEXT_FEATURE_ATTRIBUTION"),
        "selected_feature_group": selected,
        "threshold_scale": scale, "sensing_graph_sha256": graph.sha256,
        "feature_models": {
            group: {"included_features": list(fit.included_features), **_model_manifest(fit.model)}
            for group, fit in fits.items()
        },
        "calibrations": {
            group: _calibration_manifest(value) for group, value in calibrations.items()
        },
        "parent_overlap_verified": True,
        "selection_rows": selection_rows, "selection_aggregates": selection[0],
        "selection_comparisons": selection[1], "selection_checks": selection[2],
        "selection_full_vs_group": selection[3],
        "audit_rows": audit_rows, "audit_aggregates": audit_summary[0],
        "audit_comparisons": audit_summary[1], "audit_checks": audit_summary[2],
        "audit_full_vs_group": audit_summary[3],
        "root_cause": {
            "portable_local_state_sufficient": selected == "portable_local_state",
            "calendar_required": selected == "portable_plus_calendar",
            "station_identity_required": selected == "portable_plus_station",
            "full_interaction_required": selected == "full_context",
        },
        "boundaries": {
            "consumed_audit_reopened": True, "fresh_year_reopened": False,
            "selection_or_audit_fit_or_recalibration": False,
            "naive_silence_exact_mmse": False, "aggregate_iid_direct_star": True,
            "native_radio_or_energy": False, "role_or_collaboration": False,
        },
    }


__all__ = [
    "ACTIONS", "DEFAULT_CONFIG", "GROUP_ACTIONS", "_select_group",
    "load_context_feature_config", "run_context_feature_experiment",
]

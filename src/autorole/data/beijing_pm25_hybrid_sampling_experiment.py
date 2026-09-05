"""Frozen Beijing hybrid periodic/event sensing experiment."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace
from autorole.data.beijing_pm25_active_access import (
    AccessCondition,
    freeze_event_actions,
    freeze_periodic_actions,
    run_active_access_arm,
)
from autorole.data.beijing_pm25_active_access_factorial import (
    _comparison,
    _groups,
    _loss,
    _mean,
)
from autorole.data.beijing_pm25_hybrid_sampling import (
    HYBRID_POLICIES,
    HybridThresholdCalibration,
    fit_hybrid_threshold,
    fit_residual_sensing_graph,
    freeze_hybrid_actions,
    run_hybrid_arm,
)
from autorole.data.beijing_pm25_state_space import fit_model, normalized
from autorole.data.beijing_pm25_access import fit_shared_trigger


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_hybrid_sampling.yaml")
EXPECTED_SEEDS = tuple(range(2026090501, 2026090509))
CONTROLS = ("periodic3", "rotate6", "rotate8", "all12")
ELIGIBLE = ("local_burst1", "local_burst2")
WORK_FIELDS = (
    "total_tx_bytes", "total_rx_bytes", "total_listener_slot_node_units",
    "maximum_endpoint_tx_bytes", "maximum_endpoint_rx_bytes",
)


def load_hybrid_sampling_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    source, graph = value.get("source", {}), value.get("sensing_graph", {})
    calibration, matrix = value.get("calibration", {}), value.get("matrix", {})
    transport, selection, limits = (
        value.get("transport", {}), value.get("selection", {}), value.get("limits", {}),
    )
    task, model, decision = (
        value.get("task", {}), value.get("model", {}), value.get("decision", {}),
    )
    grid = calibration.get("threshold_scale_grid", {})
    if (
        value.get("schema") != "autorole.beijing_pm25_hybrid_sampling"
        or value.get("schema_version") != 1
        or value.get("id") != "beijing_pm25_hybrid_sampling_v1"
        or value.get("output_json") != "outputs/p1r_beijing/beijing_pm25_hybrid_sampling_v1.json"
        or value.get("parent", {}).get("sha256")
        != "12249b4d074a4ab0ecd3a8a8e035f63d5783df5721bb3e6fc5db10feed44efe1"
        or value.get("parent", {}).get("decision")
        != "BEIJING_ACTIVE_EVENT_TASK_SENSING_PARETO_REPLICATED"
        or value.get("parent", {}).get("result")
        != "outputs/p1r_beijing/beijing_pm25_active_access_factorial_v1.json"
        or source.get("dataset_id") != "beijing_air_quality"
        or source.get("archive_relative_to_data_root")
        != "beijing_air_quality/_downloads/beijing+multi+site+air+quality+data.zip"
        or source.get("fresh_evaluation_reopened") is not False
        or task.get("target")
        != "one_hour_ahead_normalized_pm25_at_every_observed_target_station"
        or task.get("decoder") != "train_fitted_full_VAR1_Kalman"
        or float(task.get("event_trigger_rate", -1)) != 0.25
        or float(task.get("pm25_quantum_ug_m3", -1)) != 0.1
        or task.get("local_burst_cut")
        != "current_local_event_changes_own_activity_from_next_ordinal_only"
        or task.get("inactive_current_values_visible_to_policy") is not False
        or float(model.get("ridge", -1)) != 0.01
        or float(model.get("measurement_variance_fraction_of_process_diagonal", -1)) != 0.05
        or float(model.get("minimum_variance", -1)) != 1.0e-6
        or graph.get("evidence_class")
        != "fit_only_absolute_local_residual_correlation_G_sense_not_G_radio"
        or graph.get("fit_range") != "mechanism_fit"
        or int(graph.get("neighborhood_size_including_self", -1)) != 6
        or graph.get("require_full_station_coverage") is not True
        or int(graph.get("sentinel_count", -1)) != 3
        or graph.get("sentinel_selection")
        != "maximize_full_neighborhood_coverage_then_total_best_correlation"
        or calibration.get("target") != "match_all12_r25_measurement_attempts_on_mechanism_fit"
        or tuple(matrix.get("controls", ())) != CONTROLS
        or tuple(matrix.get("hybrid_policies", ())) != HYBRID_POLICIES
        or tuple(matrix.get("admission_eligible_hybrids", ())) != ELIGIBLE
        or tuple(matrix.get("audit_arms", ()))
        != ("selected_local_hybrid", "periodic3", "rotate6", "rotate8", "all12")
        or int(matrix.get("expected_selection_rows", -1)) != 64
        or int(matrix.get("expected_audit_rows", -1)) != 40
        or tuple(transport.get("transport_seeds", ())) != EXPECTED_SEEDS
        or float(transport.get("attempt_success_probability", -1)) != 0.9
        or int(transport.get("maximum_retries", -1)) != 1
        or transport.get("outcome_namespace") != "beijing_pm25_hybrid_sampling_v1"
        or transport.get("evidence_class") != "aggregate_iid_direct_star_not_native_radio"
        or int(transport.get("frame_overhead_bytes", -1)) != 9
        or int(transport.get("measurement_payload_bytes", -1)) != 2
        or int(transport.get("status_payload_bytes", -1)) != 1
        or int(transport.get("ack_frame_bytes", -1)) != 4
        or float(grid.get("minimum", -1)) != 0.05
        or float(grid.get("maximum", -1)) != 2.0
        or int(grid.get("count", -1)) != 81
        or grid.get("spacing") != "geometric"
        or tuple(calibration.get("tie_break", ()))
        != ("absolute_report_slack", "prefer_not_over_target", "lower_scale")
        or float(selection.get("minimum_fraction_of_rotate8_gain_over_periodic", -1)) != 0.8
        or float(selection.get("maximum_steady_sensing_ratio_to_rotate8", -1)) != 0.8
        or selection.get("require_total_tx_rx_listener_and_endpoint_peaks_not_above_rotate8")
        is not True
        or tuple(selection.get("tie_break", ()))
        != ("full_field_mse", "steady_sensing_attempts", "total_listener_slots", "arm_id")
        or int(decision.get("minimum_positive_transport_seeds", -1)) != 6
        or decision.get("require_paired_seed_bootstrap_lower_above_zero") is not True
        or decision.get("require_paired_daily_bootstrap_lower_above_zero") is not True
        or float(decision.get("minimum_positive_days_fraction", -1))
        != 0.6666666666666666
        or limits.get("mechanism_select_then_consumed_audit_only") is not True
        or limits.get("no_fresh_year_reopen") is not True
        or limits.get("sentinel_wake_control_accounted") is not False
        or limits.get("no_native_radio_airtime_energy_role_learner_firmware_hardware_deployment_or_ui_claim")
        is not True
    ):
        raise ValueError("Beijing hybrid-sampling boundary changed")
    expected = {
        "model_fit": ("2013-03-01T00:00:00", "2014-03-01T00:00:00"),
        "mechanism_fit": ("2014-03-01T00:00:00", "2014-09-01T00:00:00"),
        "mechanism_select": ("2014-09-01T00:00:00", "2015-03-01T00:00:00"),
        "consumed_audit": ("2015-03-01T00:00:00", "2016-03-01T00:00:00"),
        "fresh_evaluation": ("2016-03-01T00:00:00", "2017-03-01T00:00:00"),
    }
    if any(tuple(source.get(key, ())) != interval for key, interval in expected.items()):
        raise ValueError("Beijing hybrid-sampling source split changed")
    return value


def _ranges(config: Mapping[str, object]) -> dict[str, tuple[datetime, datetime]]:
    source = config["source"]
    return {
        key: tuple(datetime.fromisoformat(str(value)) for value in source[key])  # type: ignore[index]
        for key in ("model_fit", "mechanism_fit", "mechanism_select", "consumed_audit")
    }  # type: ignore[return-value]


def _arm(policy: str) -> str:
    decoder = "received_only" if policy == "periodic3" else "naive_silence"
    return f"{policy}__dedicated__{decoder}"


def _parent_scales(parent: Mapping[str, object]) -> dict[str, float]:
    calibration = parent.get("calibration")
    if not isinstance(calibration, Mapping):
        raise ValueError("Beijing hybrid parent lacks calibration")
    result = {}
    for policy in ("all12", "rotate6", "rotate8"):
        row = calibration.get(policy)
        if not isinstance(row, Mapping):
            raise ValueError("Beijing hybrid parent calibration changed")
        result[policy] = float(row["threshold_scale"])
    return result


def _run_rows(
    trace: BeijingPM25Trace,
    model,
    trigger,
    controls: Mapping[str, object],
    hybrids: Mapping[str, object],
    config: Mapping[str, object],
    policies: Sequence[str],
) -> tuple[list[dict[str, object]], dict[tuple[int, str], list[float]]]:
    rows, daily = [], {}
    condition = AccessCondition("dedicated", _loss(config))
    transport = config["transport"]
    for seed_value in transport["transport_seeds"]:  # type: ignore[index]
        seed = int(seed_value)
        for policy in policies:
            arm = _arm(policy)
            if policy in hybrids:
                row, days = run_hybrid_arm(
                    trace, model, trigger, hybrids[policy], condition,  # type: ignore[arg-type]
                    transport_seed=seed,
                    outcome_namespace=str(transport["outcome_namespace"]),  # type: ignore[index]
                )
            else:
                decoder = "received_only" if policy == "periodic3" else "naive_silence"
                row, days = run_active_access_arm(
                    trace, model, trigger, controls[policy], condition, decoder,  # type: ignore[arg-type]
                    transport_seed=seed,
                    outcome_namespace=str(transport["outcome_namespace"]),  # type: ignore[index]
                )
            row.update({"arm": arm, "transport_seed": seed})
            rows.append(row)
            daily[(seed, arm)] = days
    return rows, daily


def _public_calibration(
    values: Mapping[str, HybridThresholdCalibration],
) -> dict[str, dict[str, float | int]]:
    return {
        policy: {
            "threshold_scale": row.scale,
            "target_measurements": row.target_measurements,
            "achieved_measurements": row.achieved_measurements,
            "absolute_slack": row.absolute_slack,
        }
        for policy, row in values.items()
    }


def _gain(candidate: float, reference: float) -> float:
    if reference <= 0:
        raise ValueError("hybrid comparison reference must be positive")
    return 1.0 - candidate / reference


def _candidate_check(
    row: Mapping[str, float],
    periodic: Mapping[str, float],
    rotate8: Mapping[str, float],
    config: Mapping[str, object],
) -> dict[str, float | bool]:
    selection = config["selection"]
    candidate_gain = _gain(row["full_field_mse"], periodic["full_field_mse"])
    rotate_gain = _gain(rotate8["full_field_mse"], periodic["full_field_mse"])
    retained = candidate_gain / rotate_gain if rotate_gain > 0 else -math.inf
    return {
        "gain_over_periodic": candidate_gain,
        "fraction_of_rotate8_gain": retained,
        "sensing_ratio_to_rotate8": row["steady_sensing_attempts"]
        / rotate8["steady_sensing_attempts"],
        "retains_task_gain": retained
        >= float(selection["minimum_fraction_of_rotate8_gain_over_periodic"]),  # type: ignore[index]
        "reduces_sensing": row["steady_sensing_attempts"]
        <= rotate8["steady_sensing_attempts"]
        * float(selection["maximum_steady_sensing_ratio_to_rotate8"]),  # type: ignore[index]
        "work_not_above_rotate8": all(row[field] <= rotate8[field] for field in WORK_FIELDS),
    }


def run_hybrid_sampling_experiment(
    design_trace: BeijingPM25Trace,
    audit_trace: BeijingPM25Trace,
    config: Mapping[str, object],
    parent: Mapping[str, object],
) -> dict[str, object]:
    if parent.get("decision") != config["parent"]["decision"]:  # type: ignore[index]
        raise ValueError("Beijing hybrid parent decision changed")
    ranges = _ranges(config)
    model = fit_model(design_trace, ranges["model_fit"][1], config)
    quantum = float(config["task"]["pm25_quantum_ug_m3"])  # type: ignore[index]
    design, audit = normalized(design_trace, model, quantum), normalized(audit_trace, model, quantum)
    trigger = fit_shared_trigger(
        design, *ranges["model_fit"], *ranges["mechanism_fit"],
        ridge=float(config["model"]["ridge"]),  # type: ignore[index]
    )
    graph = fit_residual_sensing_graph(
        design, model, *ranges["mechanism_fit"],
        neighborhood_size=int(config["sensing_graph"]["neighborhood_size_including_self"]),  # type: ignore[index]
        sentinel_count=int(config["sensing_graph"]["sentinel_count"]),  # type: ignore[index]
    )
    parent_scales = _parent_scales(parent)
    all_fit = freeze_event_actions(
        design, trigger, model, *ranges["mechanism_fit"],
        policy="all12", threshold_scale=parent_scales["all12"],
    )
    target = sum(len(step.measurements) for step in all_fit.steps)
    grid_cfg = config["calibration"]["threshold_scale_grid"]  # type: ignore[index]
    grid = tuple(np.geomspace(
        float(grid_cfg["minimum"]), float(grid_cfg["maximum"]), int(grid_cfg["count"]),
    ))
    calibration = {
        policy: fit_hybrid_threshold(
            design, trigger, graph, *ranges["mechanism_fit"], policy=policy,
            target_measurements=target, grid=grid,
        )
        for policy in HYBRID_POLICIES
    }
    control_actions = {
        policy: freeze_event_actions(
            design, trigger, model, *ranges["mechanism_select"], policy=policy,
            threshold_scale=parent_scales[policy],
        )
        for policy in ("rotate6", "rotate8", "all12")
    }
    control_actions["periodic3"] = freeze_periodic_actions(
        design, *ranges["mechanism_select"],
    )
    hybrid_actions = {
        policy: freeze_hybrid_actions(
            design, trigger, graph, *ranges["mechanism_select"], policy=policy,
            threshold_scale=calibration[policy].scale,
        )
        for policy in HYBRID_POLICIES
    }
    selection_rows, selection_daily = _run_rows(
        design, model, trigger, control_actions, hybrid_actions, config,
        CONTROLS + HYBRID_POLICIES,
    )
    if len(selection_rows) != int(config["matrix"]["expected_selection_rows"]):  # type: ignore[index]
        raise AssertionError("Beijing hybrid selection row count changed")
    groups, day_groups = _groups(selection_rows, selection_daily)
    aggregates = {arm: _mean(rows) for arm, rows in groups.items()}
    periodic_id, rotate8_id = _arm("periodic3"), _arm("rotate8")
    checks = {
        policy: _candidate_check(
            aggregates[_arm(policy)], aggregates[periodic_id], aggregates[rotate8_id], config,
        )
        for policy in ELIGIBLE
    }
    feasible = [
        policy for policy, row in checks.items()
        if bool(row["retains_task_gain"] and row["reduces_sensing"] and row["work_not_above_rotate8"])
    ]
    selected = min(
        feasible or ELIGIBLE,
        key=lambda policy: (
            aggregates[_arm(policy)]["full_field_mse"],
            aggregates[_arm(policy)]["steady_sensing_attempts"],
            aggregates[_arm(policy)]["total_listener_slot_node_units"],
            policy,
        ),
    )
    audit_policies = (selected, "periodic3", "rotate6", "rotate8", "all12")
    audit_controls = {
        policy: (
            freeze_periodic_actions(audit, *ranges["consumed_audit"])
            if policy == "periodic3" else freeze_event_actions(
                audit, trigger, model, *ranges["consumed_audit"], policy=policy,
                threshold_scale=parent_scales[policy],
            )
        )
        for policy in audit_policies if policy in CONTROLS
    }
    audit_hybrids = {
        selected: freeze_hybrid_actions(
            audit, trigger, graph, *ranges["consumed_audit"], policy=selected,
            threshold_scale=calibration[selected].scale,
        ),
    }
    audit_rows, audit_daily = _run_rows(
        audit, model, trigger, audit_controls, audit_hybrids, config, audit_policies,
    )
    if len(audit_rows) != int(config["matrix"]["expected_audit_rows"]):  # type: ignore[index]
        raise AssertionError("Beijing hybrid audit row count changed")
    audit_groups, audit_days = _groups(audit_rows, audit_daily)
    audit_aggregates = {arm: _mean(rows) for arm, rows in audit_groups.items()}
    selected_id = _arm(selected)
    audit_check = _candidate_check(
        audit_aggregates[selected_id], audit_aggregates[periodic_id],
        audit_aggregates[rotate8_id], config,
    )
    periodic_comparison = _comparison(
        audit_groups[selected_id], audit_groups[periodic_id],
        audit_days[selected_id], audit_days[periodic_id], 2026090901,
    )
    decision_cfg = config["decision"]
    final = {
        **audit_check,
        "selection_feasible": bool(feasible),
        "positive_transport_seeds": periodic_comparison["positive_transport_seeds"]
        >= int(decision_cfg["minimum_positive_transport_seeds"]),  # type: ignore[index]
        "seed_interval": periodic_comparison["paired_seed_bootstrap_95"][0] > 0,
        "day_interval": periodic_comparison["paired_daily_bootstrap_95"][0] > 0,
        "positive_days": periodic_comparison["positive_days"]
        >= math.ceil(periodic_comparison["day_count"] * float(
            decision_cfg["minimum_positive_days_fraction"],  # type: ignore[index]
        )),
    }
    pass_fields = (
        "retains_task_gain", "reduces_sensing", "work_not_above_rotate8",
        "selection_feasible", "positive_transport_seeds", "seed_interval",
        "day_interval", "positive_days",
    )
    decision = (
        "BEIJING_LOCAL_HYBRID_SENSING_PARETO_REPLICATED"
        if all(bool(final[field]) for field in pass_fields)
        else "STOP_BEIJING_LOCAL_HYBRID_SENSING_PROMOTION"
    )
    sentinel_next, sentinel_same = aggregates[_arm("sentinel3_next1")], aggregates[
        _arm("sentinel3_samecut1")
    ]
    return {
        "schema": "autorole.beijing_pm25_hybrid_sampling.result.v1",
        "decision": decision,
        "selected_candidate": selected_id,
        "sensing_graph": {
            "sha256": graph.sha256,
            "sentinels": list(graph.sentinels),
            "neighborhoods": [list(row) for row in graph.neighborhoods],
            "minimum_fit_pairs": graph.fit_pairs,
            "is_radio_graph": False,
        },
        "fit_target_measurements": target,
        "calibration": _public_calibration(calibration),
        "selection_rows": selection_rows,
        "selection_aggregates": aggregates,
        "selection_checks": checks,
        "selection_feasible_candidates": feasible,
        "audit_rows": audit_rows,
        "audit_aggregates": audit_aggregates,
        "audit_comparison_vs_periodic": periodic_comparison,
        "checks": final,
        "root_cause": {
            "sentinel_samecut_mse_gain_over_nextcut": _gain(
                sentinel_same["full_field_mse"], sentinel_next["full_field_mse"],
            ),
            "sentinel_wake_control_accounted": False,
            "local_burst_is_message_free": True,
        },
        "boundaries": {
            "fresh_year_reopened": False,
            "aggregate_iid_direct_star": True,
            "sentinel_arms_admission_eligible": False,
            "native_radio_or_energy": False,
            "role_necessity": False,
        },
    }


__all__ = [
    "DEFAULT_CONFIG", "load_hybrid_sampling_config", "run_hybrid_sampling_experiment",
]

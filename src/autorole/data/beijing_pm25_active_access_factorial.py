"""Bounded Beijing active-sensing x access root-cause experiment."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace
from autorole.data.beijing_pm25_access import fit_shared_trigger
from autorole.data.beijing_pm25_active_access import (
    ACCESS_MODES,
    SENSING_POLICIES,
    AccessCondition,
    ThresholdCalibration,
    fit_threshold_scale,
    freeze_event_actions,
    freeze_periodic_actions,
    run_active_access_arm,
)
from autorole.data.beijing_pm25_loss import LossSpec
from autorole.data.beijing_pm25_state_space import fit_model, normalized


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_active_access_factorial.yaml")
EXPECTED_SEEDS = tuple(range(2026090501, 2026090509))
EXPECTED_DECODERS = ("naive_silence", "loss_label_oracle")
MEAN_FIELDS = (
    "full_field_mse", "unreported_cell_mse", "sensing_attempts",
    "steady_sensing_attempts", "successful_senses", "measurement_frames_requested",
    "status_frames_requested", "measurement_tx_attempts", "status_tx_attempts",
    "retry_attempts", "collision_attempts", "collision_slots", "failed_frames",
    "total_tx_bytes", "total_rx_bytes", "total_listener_slot_node_units",
    "maximum_endpoint_tx_bytes", "maximum_endpoint_rx_bytes", "role_control_tx_bytes",
    "role_control_rx_bytes", "role_control_listener_slots",
)
PAIR_FIELDS = (
    "action_sha256", "transport_sha256", "sensing_attempts", "successful_senses",
    "measurement_frames_requested", "status_frames_requested", "measurement_tx_attempts",
    "status_tx_attempts", "retry_attempts", "collision_attempts", "failed_frames",
    "total_tx_bytes", "total_rx_bytes", "total_listener_slot_node_units",
    "maximum_endpoint_tx_bytes", "maximum_endpoint_rx_bytes",
)


def load_active_access_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    parent, source = value.get("parent", {}), value.get("source", {})
    calibration, matrix = value.get("calibration", {}), value.get("matrix", {})
    transport, selection, limits = (
        value.get("transport", {}), value.get("selection", {}), value.get("limits", {}),
    )
    grid = calibration.get("threshold_scale_grid", {})
    if (
        value.get("schema") != "autorole.beijing_pm25_active_access_factorial"
        or value.get("schema_version") != 1
        or value.get("id") != "beijing_pm25_active_access_factorial_v1"
        or value.get("output_json")
        != "outputs/p1r_beijing/beijing_pm25_active_access_factorial_v1.json"
        or parent.get("sha256")
        != "b974244f7e6e5bd15a6f8955c291660b81c662b6b07ef911c306380d43eaea44"
        or parent.get("decision") != "BEIJING_ONE_RETRY_FRESH_TEMPORAL_SUPPORTED"
        or source.get("fresh_evaluation_reopened") is not False
        or tuple(matrix.get("sensing_policies", ())) != SENSING_POLICIES
        or tuple(matrix.get("access_modes", ())) != ACCESS_MODES
        or tuple(matrix.get("event_decoders", ())) != EXPECTED_DECODERS
        or int(matrix.get("expected_selection_rows", -1)) != 248
        or int(matrix.get("expected_audit_rows", -1)) != 24
        or tuple(transport.get("transport_seeds", ())) != EXPECTED_SEEDS
        or float(transport.get("attempt_success_probability", -1)) != 0.9
        or int(transport.get("maximum_retries", -1)) != 1
        or transport.get("outcome_namespace") != "beijing_pm25_active_access_v1"
        or float(grid.get("minimum", -1)) != 0.05
        or float(grid.get("maximum", -1)) != 2.0
        or int(grid.get("count", -1)) != 81
        or grid.get("spacing") != "geometric"
        or float(selection.get("minimum_mse_gain_over_periodic", -1)) != 0.15
        or float(selection.get("maximum_mse_degradation_from_all12", -1)) != 0.15
        or limits.get("mechanism_select_then_consumed_audit_only") is not True
        or limits.get("no_fresh_year_reopen") is not True
    ):
        raise ValueError("Beijing active-access factorial boundary changed")
    expected_ranges = {
        "model_fit": ("2013-03-01T00:00:00", "2014-03-01T00:00:00"),
        "mechanism_fit": ("2014-03-01T00:00:00", "2014-09-01T00:00:00"),
        "mechanism_select": ("2014-09-01T00:00:00", "2015-03-01T00:00:00"),
        "consumed_audit": ("2015-03-01T00:00:00", "2016-03-01T00:00:00"),
        "fresh_evaluation": ("2016-03-01T00:00:00", "2017-03-01T00:00:00"),
    }
    if any(tuple(source.get(key, ())) != interval for key, interval in expected_ranges.items()):
        raise ValueError("Beijing active-access source split changed")
    return value


def _ranges(config: Mapping[str, object]) -> dict[str, tuple[datetime, datetime]]:
    source = config["source"]
    return {
        key: tuple(datetime.fromisoformat(str(value)) for value in source[key])  # type: ignore[index]
        for key in ("model_fit", "mechanism_fit", "mechanism_select", "consumed_audit")
    }  # type: ignore[return-value]


def _loss(config: Mapping[str, object]) -> LossSpec:
    transport = config["transport"]
    return LossSpec(
        float(transport["attempt_success_probability"]),  # type: ignore[index]
        int(transport["maximum_retries"]),  # type: ignore[index]
        int(transport["frame_overhead_bytes"]),  # type: ignore[index]
        int(transport["measurement_payload_bytes"]),  # type: ignore[index]
        int(transport["status_payload_bytes"]),  # type: ignore[index]
        int(transport["ack_frame_bytes"]),  # type: ignore[index]
    )


def _mean(rows: Sequence[Mapping[str, object]]) -> dict[str, float]:
    return {
        field: float(np.mean([float(row[field]) for row in rows])) for field in MEAN_FIELDS
    }


def _gain(candidate: float, reference: float) -> float:
    if reference <= 0 or not math.isfinite(candidate) or not math.isfinite(reference):
        raise ValueError("active-access gain inputs are invalid")
    return 1.0 - candidate / reference


def _bootstrap(left: Sequence[float], right: Sequence[float], seed: int) -> list[float]:
    candidate, reference = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if candidate.shape != reference.shape or candidate.ndim != 1 or len(candidate) < 8:
        raise ValueError("active-access paired bootstrap roster is invalid")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(candidate), size=(4000, len(candidate)))
    gains = 1.0 - candidate[picks].mean(axis=1) / reference[picks].mean(axis=1)
    return [float(value) for value in np.quantile(gains, (0.025, 0.975))]


def _comparison(
    candidate: Sequence[Mapping[str, object]],
    reference: Sequence[Mapping[str, object]],
    candidate_days: Sequence[Sequence[float]],
    reference_days: Sequence[Sequence[float]],
    seed: int,
) -> dict[str, object]:
    left = [float(row["full_field_mse"]) for row in candidate]
    right = [float(row["full_field_mse"]) for row in reference]
    left_days = np.asarray(candidate_days).mean(axis=0)
    right_days = np.asarray(reference_days).mean(axis=0)
    if left_days.shape != right_days.shape:
        raise ValueError("active-access daily comparison roster changed")
    return {
        "mean_full_field_mse_gain": _gain(float(np.mean(left)), float(np.mean(right))),
        "positive_transport_seeds": sum(a < b for a, b in zip(left, right)),
        "transport_seed_count": len(left),
        "paired_seed_bootstrap_95": _bootstrap(left, right, seed),
        "positive_days": int(np.sum(left_days < right_days)),
        "day_count": len(left_days),
        "paired_daily_bootstrap_95": _bootstrap(left_days, right_days, seed + 100),
    }


def _arm(policy: str, access: str, decoder: str) -> str:
    return f"{policy}__{access}__{decoder}"


def _run_matrix(
    trace: BeijingPM25Trace,
    model,
    trigger,
    actions: Mapping[str, object],
    config: Mapping[str, object],
) -> tuple[list[dict[str, object]], dict[tuple[int, str], list[float]]]:
    rows: list[dict[str, object]] = []
    daily: dict[tuple[int, str], list[float]] = {}
    loss = _loss(config)
    transport = config["transport"]
    for seed_value in transport["transport_seeds"]:  # type: ignore[index]
        seed = int(seed_value)
        periodic_id = _arm("periodic3", "dedicated", "received_only")
        row, days = run_active_access_arm(
            trace, model, trigger, actions["periodic3"],  # type: ignore[arg-type]
            AccessCondition("dedicated", loss), "received_only", transport_seed=seed,
            outcome_namespace=str(transport["outcome_namespace"]),  # type: ignore[index]
        )
        row.update({"arm": periodic_id, "transport_seed": seed})
        rows.append(row)
        daily[(seed, periodic_id)] = days
        for policy in SENSING_POLICIES:
            for access in ACCESS_MODES:
                paired = []
                for decoder in EXPECTED_DECODERS:
                    arm = _arm(policy, access, decoder)
                    row, days = run_active_access_arm(
                        trace, model, trigger, actions[policy],  # type: ignore[arg-type]
                        AccessCondition(access, loss), decoder, transport_seed=seed,
                        outcome_namespace=str(transport["outcome_namespace"]),  # type: ignore[index]
                    )
                    row.update({"arm": arm, "transport_seed": seed})
                    rows.append(row)
                    daily[(seed, arm)] = days
                    paired.append(row)
                for field in PAIR_FIELDS:
                    if len({str(item[field]) for item in paired}) != 1:
                        raise AssertionError(f"decoder changed paired action/transport field: {field}")
    return rows, daily


def _groups(
    rows: Sequence[Mapping[str, object]], daily: Mapping[tuple[int, str], list[float]],
) -> tuple[dict[str, list[Mapping[str, object]]], dict[str, list[list[float]]]]:
    grouped: dict[str, list[Mapping[str, object]]] = {}
    day_groups: dict[str, list[list[float]]] = {}
    for row in rows:
        arm, seed = str(row["arm"]), int(row["transport_seed"])
        grouped.setdefault(arm, []).append(row)
        day_groups.setdefault(arm, []).append(daily[(seed, arm)])
    return grouped, day_groups


def _calibrations(
    trace: BeijingPM25Trace, model, trigger, fit_range: tuple[datetime, datetime],
    config: Mapping[str, object],
) -> tuple[dict[str, ThresholdCalibration], int]:
    grid_cfg = config["calibration"]["threshold_scale_grid"]  # type: ignore[index]
    grid = tuple(np.geomspace(
        float(grid_cfg["minimum"]), float(grid_cfg["maximum"]), int(grid_cfg["count"]),
    ))
    all_action = freeze_event_actions(
        trace, trigger, model, *fit_range, policy="all12", threshold_scale=1.0,
    )
    target = sum(len(step.measurements) for step in all_action.steps)
    result = {
        "all12": ThresholdCalibration("all12", 1.0, target, target, 0, grid),
    }
    for policy in SENSING_POLICIES[1:]:
        result[policy] = fit_threshold_scale(
            trace, trigger, model, *fit_range, policy=policy,
            target_measurements=target, grid=grid,
        )
    return result, target


def _calibration_public(calibration: Mapping[str, ThresholdCalibration]) -> dict[str, object]:
    return {
        policy: {
            "threshold_scale": row.scale,
            "target_measurements": row.target_measurements,
            "achieved_measurements": row.achieved_measurements,
            "absolute_slack": row.absolute_slack,
        }
        for policy, row in calibration.items()
    }


def run_active_access_factorial(
    design_trace: BeijingPM25Trace,
    audit_trace: BeijingPM25Trace,
    config: Mapping[str, object],
    parent: Mapping[str, object],
) -> dict[str, object]:
    if parent.get("decision") != config["parent"]["decision"]:  # type: ignore[index]
        raise ValueError("Beijing active-access parent decision changed")
    ranges = _ranges(config)
    model = fit_model(design_trace, ranges["model_fit"][1], config)
    quantum = float(config["task"]["pm25_quantum_ug_m3"])  # type: ignore[index]
    design, audit = normalized(design_trace, model, quantum), normalized(audit_trace, model, quantum)
    trigger = fit_shared_trigger(
        design, *ranges["model_fit"], *ranges["mechanism_fit"],
        ridge=float(config["model"]["ridge"]),  # type: ignore[index]
    )
    calibration, target = _calibrations(
        design, model, trigger, ranges["mechanism_fit"], config,
    )
    selection_actions = {
        policy: freeze_event_actions(
            design, trigger, model, *ranges["mechanism_select"], policy=policy,
            threshold_scale=calibration[policy].scale,
        ) for policy in SENSING_POLICIES
    }
    selection_actions["periodic3"] = freeze_periodic_actions(
        design, *ranges["mechanism_select"],
    )
    selection_rows, selection_daily = _run_matrix(
        design, model, trigger, selection_actions, config,
    )
    if len(selection_rows) != int(config["matrix"]["expected_selection_rows"]):  # type: ignore[index]
        raise AssertionError("active-access selection matrix count changed")
    groups, day_groups = _groups(selection_rows, selection_daily)
    aggregates = {arm: _mean(rows) for arm, rows in groups.items()}
    periodic_id = _arm("periodic3", "dedicated", "received_only")
    all_id = _arm("all12", "dedicated", "naive_silence")
    periodic, all_event = aggregates[periodic_id], aggregates[all_id]
    selection_cfg = config["selection"]
    candidates, candidate_checks = [], {}
    for policy in SENSING_POLICIES[1:]:
        for access in ACCESS_MODES:
            arm = _arm(policy, access, "naive_silence")
            row = aggregates[arm]
            comparison_periodic = _comparison(
                groups[arm], groups[periodic_id], day_groups[arm], day_groups[periodic_id],
                2026090600 + len(candidate_checks),
            )
            comparison_all = _comparison(
                groups[arm], groups[all_id], day_groups[arm], day_groups[all_id],
                2026090700 + len(candidate_checks),
            )
            checks = {
                "steady_sensing": row["steady_sensing_attempts"]
                <= all_event["steady_sensing_attempts"]
                * float(selection_cfg["maximum_steady_sensing_ratio_to_all12"]),  # type: ignore[index]
                "gain_over_periodic": comparison_periodic["mean_full_field_mse_gain"]
                >= float(selection_cfg["minimum_mse_gain_over_periodic"]),  # type: ignore[index]
                "bounded_from_all12": -comparison_all["mean_full_field_mse_gain"]
                <= float(selection_cfg["maximum_mse_degradation_from_all12"]),  # type: ignore[index]
                "all12_work_guard": all(
                    row[field] <= all_event[field] for field in (
                        "measurement_frames_requested", "total_tx_bytes", "total_rx_bytes",
                        "total_listener_slot_node_units", "maximum_endpoint_tx_bytes",
                        "maximum_endpoint_rx_bytes",
                    )
                ),
            }
            candidate_checks[arm] = {
                "checks": checks,
                "vs_periodic": comparison_periodic,
                "vs_all12": comparison_all,
            }
            if all(checks.values()):
                candidates.append(arm)
    fallback = [
        _arm(policy, access, "naive_silence")
        for policy in SENSING_POLICIES[1:] for access in ACCESS_MODES
    ]
    selected = min(
        candidates or fallback,
        key=lambda arm: (
            aggregates[arm]["full_field_mse"], aggregates[arm]["sensing_attempts"],
            aggregates[arm]["total_listener_slot_node_units"], arm,
        ),
    )
    selected_policy, selected_access, _ = selected.split("__")
    audit_actions = {
        selected_policy: freeze_event_actions(
            audit, trigger, model, *ranges["consumed_audit"], policy=selected_policy,
            threshold_scale=calibration[selected_policy].scale,
        ),
        "all12": freeze_event_actions(
            audit, trigger, model, *ranges["consumed_audit"], policy="all12", threshold_scale=1.0,
        ),
        "periodic3": freeze_periodic_actions(audit, *ranges["consumed_audit"]),
    }
    loss, transport = _loss(config), config["transport"]
    audit_rows, audit_daily = [], {}
    audit_specs = (
        (selected, selected_policy, selected_access, "naive_silence"),
        (all_id, "all12", "dedicated", "naive_silence"),
        (periodic_id, "periodic3", "dedicated", "received_only"),
    )
    for seed_value in transport["transport_seeds"]:  # type: ignore[index]
        seed = int(seed_value)
        for arm, policy, access, decoder in audit_specs:
            row, days = run_active_access_arm(
                audit, model, trigger, audit_actions[policy], AccessCondition(access, loss), decoder,
                transport_seed=seed, outcome_namespace=str(transport["outcome_namespace"]),  # type: ignore[index]
            )
            row.update({"arm": arm, "transport_seed": seed})
            audit_rows.append(row)
            audit_daily[(seed, arm)] = days
    if len(audit_rows) != int(config["matrix"]["expected_audit_rows"]):  # type: ignore[index]
        raise AssertionError("active-access audit matrix count changed")
    audit_groups, audit_day_groups = _groups(audit_rows, audit_daily)
    audit_aggregates = {arm: _mean(rows) for arm, rows in audit_groups.items()}
    audit_periodic = _comparison(
        audit_groups[selected], audit_groups[periodic_id],
        audit_day_groups[selected], audit_day_groups[periodic_id], 2026090801,
    )
    audit_all = _comparison(
        audit_groups[selected], audit_groups[all_id],
        audit_day_groups[selected], audit_day_groups[all_id], 2026090802,
    )
    candidate = audit_aggregates[selected]
    audit_base = audit_aggregates[all_id]
    decision_cfg = config["decision"]
    final_checks = {
        "selection_feasible": bool(candidates),
        "gain_over_periodic": audit_periodic["mean_full_field_mse_gain"]
        >= float(selection_cfg["minimum_mse_gain_over_periodic"]),  # type: ignore[index]
        "bounded_from_all12": -audit_all["mean_full_field_mse_gain"]
        <= float(selection_cfg["maximum_mse_degradation_from_all12"]),  # type: ignore[index]
        "seed_robust": audit_periodic["positive_transport_seeds"]
        >= int(decision_cfg["minimum_positive_transport_seeds"]),  # type: ignore[index]
        "seed_interval": audit_periodic["paired_seed_bootstrap_95"][0] > 0,
        "day_interval": audit_periodic["paired_daily_bootstrap_95"][0] > 0,
        "positive_days": audit_periodic["positive_days"]
        >= math.ceil(audit_periodic["day_count"] * float(decision_cfg["minimum_positive_days_fraction"])),  # type: ignore[index]
        "steady_sensing": candidate["steady_sensing_attempts"]
        <= audit_base["steady_sensing_attempts"]
        * float(selection_cfg["maximum_steady_sensing_ratio_to_all12"]),  # type: ignore[index]
        "all12_work_guard": all(
            candidate[field] <= audit_base[field] for field in (
                "measurement_frames_requested", "total_tx_bytes", "total_rx_bytes",
                "total_listener_slot_node_units", "maximum_endpoint_tx_bytes",
                "maximum_endpoint_rx_bytes",
            )
        ),
    }
    hash_oracle_pass = {
        _arm(policy, access, "loss_label_oracle"): _gain(
            aggregates[_arm(policy, access, "loss_label_oracle")]["full_field_mse"],
            periodic["full_field_mse"],
        ) >= float(decision_cfg["hash_stop_if_loss_label_oracle_fails_periodic_gain"])
        for policy in SENSING_POLICIES for access in ("hash4", "hash6")
    }
    covariance_roles = {}
    for count in (6, 8):
        covariance = aggregates[_arm(f"covariance{count}_epoch6", "dedicated", "naive_silence")]
        rotate = aggregates[_arm(f"rotate{count}", "dedicated", "naive_silence")]
        covariance_roles[str(count)] = {
            "mse_gain_over_rotate": _gain(covariance["full_field_mse"], rotate["full_field_mse"]),
            "all_work_not_above_rotate": all(covariance[field] <= rotate[field] for field in (
                "total_tx_bytes", "total_rx_bytes", "total_listener_slot_node_units",
                "maximum_endpoint_tx_bytes", "maximum_endpoint_rx_bytes",
            )),
        }
    return {
        "schema": "autorole.beijing_pm25_active_access_factorial.result.v1",
        "calibration": _calibration_public(calibration),
        "fit_target_measurements": target,
        "selection_rows": selection_rows,
        "selection_aggregates": aggregates,
        "candidate_checks": candidate_checks,
        "selected_candidate": selected,
        "selection_feasible_candidates": candidates,
        "audit_rows": audit_rows,
        "audit_aggregates": audit_aggregates,
        "audit_comparisons": {"vs_periodic": audit_periodic, "vs_all12": audit_all},
        "root_cause": {
            "hash_oracle_passes_periodic_task_gate": hash_oracle_pass,
            "covariance_role_vs_same_k_rotate": covariance_roles,
        },
        "checks": final_checks,
        "decision": (
            "BEIJING_ACTIVE_EVENT_TASK_SENSING_PARETO_REPLICATED"
            if all(final_checks.values()) else "STOP_OR_REWORK_BEIJING_ACTIVE_ACCESS"
        ),
        "boundaries": {
            "mechanism_select_then_consumed_audit_only": True,
            "fresh_year_reopened": False,
            "native_radio_or_energy": False,
            "role_necessity": False,
        },
    }


__all__ = ["load_active_access_config", "run_active_access_factorial"]

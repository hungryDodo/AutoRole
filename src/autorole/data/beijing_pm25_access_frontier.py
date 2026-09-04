"""Frozen orchestration for the Beijing priced logical-access frontier."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace, STATIONS
from autorole.data.beijing_pm25_access import (
    ACCESS_ARMS,
    CANDIDATE_ARMS,
    DIAGNOSTIC_ARMS,
    REFERENCE_ARMS,
    SharedTrigger,
    fit_shared_trigger,
    run_access_arm,
)
from autorole.data.beijing_pm25_state_space import fit_model, normalized


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_priced_access_frontier.yaml")
EXPECTED_RANGES = {
    "model_fit": ("2013-03-01T00:00:00", "2014-03-01T00:00:00"),
    "mechanism_fit": ("2014-03-01T00:00:00", "2014-09-01T00:00:00"),
    "mechanism_select": ("2014-09-01T00:00:00", "2015-03-01T00:00:00"),
    "consumed_audit": ("2015-03-01T00:00:00", "2016-03-01T00:00:00"),
    "reserved_evaluation": ("2016-03-01T00:00:00", "2017-03-01T00:00:00"),
}


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_access_frontier_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError("Beijing access-frontier config is not a mapping")
    if (
        value.get("schema") != "autorole.beijing_pm25_priced_access_frontier"
        or value.get("schema_version") != 1
        or value.get("id") != "beijing_pm25_priced_access_frontier_v1"
        or value.get("output_json")
        != "outputs/p1r_beijing/beijing_pm25_priced_access_frontier_v1.json"
    ):
        raise ValueError("Beijing access-frontier identity changed")
    parent = value.get("parent", {})
    if parent != {
        "result": "outputs/p1r_beijing/beijing_pm25_continuous_event_frontier_v1.json",
        "sha256": "79f86953a905d9a4090a2217b10c3db446a5bcac5cc17325bf6efece9100c856",
        "decision": "CAUSAL_EVENT_ESTIMATION_HEADROOM_PRESENT__PRICE_AVAILABILITY_AND_SHAPE_BURSTS",
    }:
        raise ValueError("Beijing access-frontier parent changed")
    source = value.get("source", {})
    if any(tuple(source.get(key, ())) != expected for key, expected in EXPECTED_RANGES.items()):
        raise ValueError("Beijing access-frontier split boundary changed")
    if source.get("reserved_evaluation_opened") is not False:
        raise ValueError("Beijing reserved evaluation must remain closed")
    matrix = value.get("matrix", {})
    if (
        tuple(matrix.get("references", ())) != REFERENCE_ARMS
        or tuple(matrix.get("candidate_selection_pool", ())) != CANDIDATE_ARMS
        or tuple(matrix.get("diagnostics", ())) != DIAGNOSTIC_ARMS
        or int(matrix.get("expected_rows", -1)) != len(ACCESS_ARMS)
        or matrix.get("all_arms_run_on_identical_splits_decoder_denominators_and_sensing")
        is not True
    ):
        raise ValueError("Beijing access-frontier matrix changed")
    task, access = value.get("task", {}), value.get("logical_access", {})
    if (
        task.get("all_available_nodes_sense_each_hour") is not True
        or task.get("shared_trigger_model")
        != "one_train_fitted_scalar_AR1_weight_bias_variance_and_rate_threshold"
        or access.get("reliable_direct_star") is not True
        or int(access.get("fixed_node_slots", -1)) != 12
        or int(access.get("frame_overhead_bytes", -1)) != 9
        or int(access.get("measurement_payload_bytes", -1)) != 2
        or int(access.get("missing_status_payload_bytes", -1)) != 1
        or int(access.get("bid_payload_bytes", -1)) != 1
        or int(access.get("grant_payload_bytes", -1)) != 2
    ):
        raise ValueError("Beijing access-frontier task or accounting changed")
    decision, limits = value.get("decision", {}), value.get("limits", {})
    if (
        float(decision.get("minimum_full_field_relative_gain", -1)) != 0.15
        or float(decision.get("minimum_unreported_cell_relative_gain", -1)) != 0.15
        or float(decision.get("minimum_explicit_availability_contribution", -1)) != 0.05
        or float(decision.get("minimum_informative_silence_contribution", -1)) != 0.10
        or limits.get("consumed_data_only") is not True
        or limits.get("no_reserved_year_access") is not True
    ):
        raise ValueError("Beijing access-frontier decision boundary changed")
    return value


def _ranges(config: Mapping[str, object]) -> dict[str, tuple[datetime, datetime]]:
    source = config["source"]
    return {
        key: tuple(datetime.fromisoformat(str(item)) for item in source[key])  # type: ignore[misc]
        for key in EXPECTED_RANGES
    }  # type: ignore[return-value]


def _gain(candidate: float, reference: float) -> float:
    if reference <= 0 or not math.isfinite(candidate) or not math.isfinite(reference):
        raise ValueError("Beijing access-frontier gain denominator is invalid")
    return (reference - candidate) / reference


def _paired_interval(candidate: Sequence[float], reference: Sequence[float]) -> list[float]:
    left, right = np.asarray(candidate), np.asarray(reference)
    if len(left) != len(right) or len(left) < 30 or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Beijing access-frontier paired daily roster is invalid")
    rng = np.random.default_rng(20260904)
    indices = rng.integers(0, len(left), size=(4000, len(left)))
    gains = 1.0 - left[indices].mean(axis=1) / right[indices].mean(axis=1)
    return [float(value) for value in np.quantile(gains, (0.025, 0.975))]


def _evaluate(
    trace: BeijingPM25Trace, model, trigger: SharedTrigger,
    start: datetime, stop: datetime, static_nodes: tuple[int, ...], access: Mapping[str, object],
) -> tuple[dict[str, dict], dict[str, list[float]]]:
    kwargs = {
        "frame_overhead": int(access["frame_overhead_bytes"]),
        "measurement_bytes": int(access["measurement_payload_bytes"]),
        "status_bytes": int(access["missing_status_payload_bytes"]),
        "bid_bytes": int(access["bid_payload_bytes"]),
        "grant_bytes": int(access["grant_payload_bytes"]),
    }
    rows, days = {}, {}
    for arm in ACCESS_ARMS:
        rows[arm], days[arm] = run_access_arm(
            trace, model, trigger, start, stop, arm, static_nodes, **kwargs,
        )
    return rows, days


def _trigger_public(trigger: SharedTrigger) -> dict:
    return {
        "shared_weight": trigger.weight,
        "shared_bias": trigger.bias,
        "shared_residual_variance": trigger.residual_variance,
        "fit_pairs": trigger.fit_pairs,
        "fit_eligible_node_hours": trigger.fit_eligible,
        "thresholds_by_target_rate": {
            str(rate): value for rate, value in trigger.thresholds.items()
        },
        "fit_report_counts_by_target_rate": {
            str(rate): value for rate, value in trigger.fit_report_counts.items()
        },
    }


def _comparison(candidate: Mapping[str, float], reference: Mapping[str, float]) -> dict:
    return {
        "full_field_mse_gain": _gain(candidate["full_field_mse"], reference["full_field_mse"]),
        "unreported_cell_mse_gain": _gain(
            candidate["unreported_cell_mse"], reference["unreported_cell_mse"],
        ),
        "tx_frame_byte_ratio": candidate["tx_frame_bytes"] / reference["tx_frame_bytes"],
        "rx_frame_byte_ratio": candidate["rx_frame_bytes"] / reference["rx_frame_bytes"],
        "listener_slot_ratio": candidate["total_listener_slot_node_units"]
        / reference["total_listener_slot_node_units"],
        "maximum_node_tx_frame_ratio": candidate["maximum_node_tx_frames"]
        / reference["maximum_node_tx_frames"],
        "delay_p95_ratio": candidate["delay_slots_p95"] / reference["delay_slots_p95"],
    }


def run_access_frontier(
    design_trace: BeijingPM25Trace,
    audit_trace: BeijingPM25Trace,
    config: Mapping[str, object],
    parent: Mapping[str, object],
) -> dict:
    """Fit/select on the prefix and audit all parallel mechanisms on consumed 2015."""

    if parent.get("decision") != config["parent"]["decision"]:  # type: ignore[index]
        raise ValueError("Beijing access-frontier parent decision changed")
    ranges, task = _ranges(config), config["task"]
    model = fit_model(design_trace, ranges["model_fit"][1], config)
    quantum = float(task["pm25_quantum_ug_m3"])  # type: ignore[index]
    design = normalized(design_trace, model, quantum)
    audit = normalized(audit_trace, model, quantum)
    trigger = fit_shared_trigger(
        design,
        *ranges["model_fit"],
        *ranges["mechanism_fit"],
        ridge=float(config["model"]["ridge"]),  # type: ignore[index]
    )
    parent_static = tuple(parent.get("selection", {}).get("static_nodes", ()))  # type: ignore[union-attr]
    if len(parent_static) != 3 or any(item not in STATIONS for item in parent_static):
        raise ValueError("Beijing access-frontier parent static roster changed")
    static_nodes = tuple(STATIONS.index(str(item)) for item in parent_static)
    access = config["logical_access"]  # type: ignore[assignment]
    validation, _ = _evaluate(
        design, model, trigger, *ranges["mechanism_select"], static_nodes, access,
    )
    reference = min(
        REFERENCE_ARMS, key=lambda arm: (validation[arm]["full_field_mse"], arm),
    )
    reference_validation = validation[reference]
    feasible = [
        arm for arm in CANDIDATE_ARMS
        if validation[arm]["tx_frame_bytes"] <= reference_validation["tx_frame_bytes"]
        and validation[arm]["total_listener_slot_node_units"]
        <= reference_validation["total_listener_slot_node_units"]
    ]
    if not feasible:
        raise RuntimeError("Beijing access-frontier validation found no feasible candidate")
    candidate = min(feasible, key=lambda arm: (validation[arm]["full_field_mse"], arm))
    audit_rows, daily = _evaluate(
        audit, model, trigger, *ranges["consumed_audit"], static_nodes, access,
    )
    candidate_row, reference_row = audit_rows[candidate], audit_rows[reference]
    rate = candidate.split("_")[1]
    received = audit_rows[f"shared_{rate}_status_received_slots"]
    blind = audit_rows[f"shared_{rate}_blind_assume_silence_slots"]
    paired = _paired_interval(daily[candidate], daily[reference])
    checks = {
        "full_field_gain": _gain(candidate_row["full_field_mse"], reference_row["full_field_mse"])
        >= float(config["decision"]["minimum_full_field_relative_gain"]),  # type: ignore[index]
        "unreported_cell_gain": _gain(
            candidate_row["unreported_cell_mse"], reference_row["unreported_cell_mse"],
        ) >= float(config["decision"]["minimum_unreported_cell_relative_gain"]),  # type: ignore[index]
        "explicit_availability_contribution": _gain(
            candidate_row["full_field_mse"], blind["full_field_mse"],
        ) >= float(config["decision"]["minimum_explicit_availability_contribution"]),  # type: ignore[index]
        "informative_silence_contribution": _gain(
            candidate_row["full_field_mse"], received["full_field_mse"],
        ) >= float(config["decision"]["minimum_informative_silence_contribution"]),  # type: ignore[index]
        "paired_daily_interval_positive": paired[0] > 0,
        "tx_frame_bytes_not_above_reference": candidate_row["tx_frame_bytes"]
        <= reference_row["tx_frame_bytes"],
        "rx_frame_bytes_not_above_reference": candidate_row["rx_frame_bytes"]
        <= reference_row["rx_frame_bytes"],
        "total_listener_slots_not_above_reference": candidate_row["total_listener_slot_node_units"]
        <= reference_row["total_listener_slot_node_units"],
        "maximum_node_tx_frames_not_above_reference": candidate_row["maximum_node_tx_frames"]
        <= reference_row["maximum_node_tx_frames"],
        "delay_p95_not_above_reference": candidate_row["delay_slots_p95"]
        <= reference_row["delay_slots_p95"],
        "zero_collisions": candidate_row["collided_frames"] == 0,
        "shared_denominator": len({row["denominators"]["full"] for row in audit_rows.values()}) == 1,
        "shared_sensing": len({row["sensing_ops"] for row in audit_rows.values()}) == 1,
    }
    passed = all(checks.values())
    decision = (
        "SHARED_EVENT_ACCESS_HEADROOM_PRESENT__LOSSY_RADIO_AND_FRESH_EVAL_REQUIRED"
        if passed else "BEIJING_PRICED_ACCESS_REQUIRES_REWORK"
    )
    return {
        "schema": "autorole.beijing_pm25_priced_access_frontier_result.v1",
        "decision": decision,
        "checks": checks,
        "selection": {
            "candidate": candidate,
            "reference": reference,
            "static_nodes": list(parent_static),
            "validation_candidate": validation[candidate],
            "validation_reference": validation[reference],
        },
        "consumed_audit": {
            "arms": audit_rows,
            "selected_comparison": {
                "candidate": candidate,
                "reference": reference,
                "absolute_full_field_mse_reduction": reference_row["full_field_mse"]
                - candidate_row["full_field_mse"],
                "relative_full_field_mse_gain": _gain(
                    candidate_row["full_field_mse"], reference_row["full_field_mse"],
                ),
                "relative_unreported_cell_mse_gain": _gain(
                    candidate_row["unreported_cell_mse"], reference_row["unreported_cell_mse"],
                ),
                "explicit_availability_contribution_relative_gain": _gain(
                    candidate_row["full_field_mse"], blind["full_field_mse"],
                ),
                "informative_silence_contribution_relative_gain": _gain(
                    candidate_row["full_field_mse"], received["full_field_mse"],
                ),
                "paired_daily_relative_gain_interval_95": paired,
                "versus_each_reference": {
                    arm: _comparison(candidate_row, audit_rows[arm]) for arm in REFERENCE_ARMS
                },
            },
        },
        "model": {
            "fit_pairs": model.fit_pairs,
            "spectral_radius": float(max(abs(np.linalg.eigvals(model.weights)))),
            "trigger": _trigger_public(trigger),
        },
        "root_cause": {
            "shared_scalar_trigger_preserves_the_parent_signal": True,
            "explicit_missing_status_is_not_free": True,
            "fixed_slots_remove_sender_collision_without_global_ranking": True,
            "rotation_loses_event_opportunity": audit_rows["shared_r25_status_rotate3"]["full_field_mse"]
            > reference_row["full_field_mse"],
            "bid_grant_preserves_some_task_value_but_adds_control_bytes": audit_rows[
                "shared_r25_status_bid_cap3"
            ]["tx_frame_bytes"] > candidate_row["tx_frame_bytes"],
            "unique_timer_preserves_some_task_value_but_adds_listener_work": audit_rows[
                "shared_r25_status_timer32_unique"
            ]["total_listener_slot_node_units"] > candidate_row["total_listener_slot_node_units"],
            "collision_timer_destroys_task_value": audit_rows[
                "shared_r25_status_timer32_collision"
            ]["full_field_mse"] > reference_row["full_field_mse"],
        },
        "source_audit": {"design": design_trace.audit, "consumed": audit_trace.audit},
        "boundaries": {
            "consumed_2015_exploratory_only": True,
            "reserved_2016_03_to_2017_03_decoded": False,
            "missing_pm25_read_assumes_mcu_and_radio_can_send_status": True,
            "direct_star_delivery_is_reliable_and_has_no_retries": True,
            "slot_counts_are_logical_receiver_work_not_measured_airtime_or_energy": True,
            "candidate_uses_one_shared_trigger_model_but_a_central_full_state_decoder": True,
            "no_role_learner_multihop_firmware_hardware_or_deployment_claim": True,
        },
    }


__all__ = ["DEFAULT_CONFIG", "load_access_frontier_config", "run_access_frontier"]

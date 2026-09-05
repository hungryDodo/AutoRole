"""Consumed Intel receiver-belief and amortized-feedback factorial."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
import hashlib
import json
import math

import numpy as np
import pandas as pd

from autorole.data.intel_block_feedback import (
    expected_block_feedback_combined_bytes,
)
from autorole.data.intel_directed_link import parse_selected_prr_matrix
from autorole.data.intel_event_attribution import ActionStep, ActionTrace, build_action_trace
from autorole.data.intel_event_expected_value_frontier import _run_one
from autorole.data.intel_event_link_config import EXPECTED_NODE_ROSTER, RANGE_KEYS
from autorole.data.intel_event_link_frontier import _indices
from autorole.data.intel_event_link_mechanisms import choose_etx_tree
from autorole.data.intel_event_load_feedback_frontier import _fit
from autorole.data.intel_event_rate_control import validation_logical_transmit_hotspot
from autorole.data.intel_freshness_health_factorial import _build_traces as freshness_traces
from autorole.data.intel_freshness_health_scoring import RAW_VIEW, score_target_view
from autorole.data.intel_material_error_age import (
    fit_material_tolerances,
    material_error_age_metrics,
)
from autorole.data.intel_material_risk_factorial import (
    _compact_material,
    _compact_summary,
    _mechanism,
    _verify_parent_controls,
)
from autorole.data.intel_receiver_belief import (
    expected_delivery_probabilities,
    expected_transport_work_weights,
    fit_receiver_belief_calibration,
)
from autorole.data.intel_receiver_belief_config import (
    AUDIT_SEEDS,
    CANDIDATES,
    CONTROLS,
    DESIGN_SEEDS,
    MECHANISMS,
)
from autorole.data.intel_receiver_belief_hybrid import (
    fit_hybrid_receiver_calibration,
)
from autorole.data.intel_receiver_belief_run import (
    ReceiverBeliefMechanism,
    run_receiver_belief_mechanism,
)
from autorole.data.intel_receiver_belief_scoring import evaluate_receiver_phase
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


CANDIDATE_SPECS = {
    CANDIDATES[0]: ("belief", "expected_state", None, None, None),
    CANDIDATES[1]: ("belief", "bounded_mixture", None, None, None),
    CANDIDATES[2]: ("belief", "bounded_mixture", 8, None, None),
    CANDIDATES[3]: ("belief", "bounded_mixture", 8, 16, None),
    CANDIDATES[4]: ("hybrid", "bounded_mixture", None, None, None),
    CANDIDATES[5]: ("hybrid", "bounded_mixture", None, None, 12),
}


def _ensure_sink_local_trace(
    trace: ActionTrace,
    observed: np.ndarray,
    local_sink_index: int,
) -> ActionTrace:
    """Expose an already-sensed root value locally without adding a network packet."""

    mask = np.asarray(observed, dtype=bool)
    if (
        not isinstance(trace, ActionTrace)
        or mask.ndim != 2
        or type(local_sink_index) is not int
        or not 0 <= local_sink_index < mask.shape[1]
        or any(step.current_step >= len(mask) for step in trace.steps)
    ):
        raise ValueError("Intel sink-local trace inputs are invalid")
    steps = []
    digest = hashlib.sha256()
    for step in trace.steps:
        selected = set(step.selected)
        if mask[step.current_step, local_sink_index]:
            selected.add(local_sink_index)
        selected_tuple = tuple(sorted(selected))
        retained_silence = [
            (node, center, noise)
            for node, center, noise in zip(
                step.silent, step.silent_centers, step.silent_noise
            )
            if node != local_sink_index
        ]
        steps.append(ActionStep(
            step.ordinal,
            step.current_step,
            step.target_step,
            selected_tuple,
            tuple(row[0] for row in retained_silence),
            tuple(row[1] for row in retained_silence),
            tuple(row[2] for row in retained_silence),
        ))
        digest.update(json.dumps(selected_tuple, separators=(",", ":")).encode())
    return ActionTrace(
        trace.selector,
        tuple(steps),
        sum(len(step.selected) for step in steps),
        sum(len(step.selected) for step in steps[1:]),
        trace.sensing_ops,
        trace.missing_status_frames,
        trace.availability_probe_frames,
        digest.hexdigest(),
    )


def _control_traces(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: np.ndarray,
    model,
    calibration,
    static: tuple[int, ...],
    diagonal_static: tuple[int, ...],
    tree,
    hotspot,
    expected_config: Mapping[str, object],
    parent_horizon: Mapping[str, object],
    phase: str,
) -> tuple[dict[str, ActionTrace], dict[str, object]]:
    original, _ = freshness_traces(
        normalized, observed, indices, model, calibration, static,
        diagonal_static, tree, hotspot, expected_config,
    )
    parent_controls = {name: original[name] for name in CONTROLS}
    _verify_parent_controls(parent_horizon, phase, parent_controls)
    sink = EXPECTED_NODE_ROSTER.index(tree.root)
    corrected = {
        name: _ensure_sink_local_trace(trace, observed, sink)
        for name, trace in parent_controls.items()
    }
    return corrected, {
        name: {
            "parent_action_sha256": parent_controls[name].action_sha256,
            "sink_local_action_sha256": corrected[name].action_sha256,
            "sink_local_uses": sum(
                sink in step.selected for step in corrected[name].steps
            ),
            "requested_network_reports": sum(
                len(tuple(node for node in step.selected if node != sink))
                for step in corrected[name].steps
            ),
        }
        for name in CONTROLS
    }


def _candidate_calibrations(
    normalized: np.ndarray,
    observed: np.ndarray,
    ranges: Mapping[str, np.ndarray],
    model,
    trigger_calibration,
    tolerance,
    static: Sequence[int],
    joint_price: np.ndarray,
    tree,
    transport: Mapping[str, object],
    config: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    retries = int(transport["max_retries"])
    probabilities = expected_delivery_probabilities(
        tree, EXPECTED_NODE_ROSTER, max_retries=retries
    )
    work_weights = expected_transport_work_weights(
        tree,
        EXPECTED_NODE_ROSTER,
        max_retries=retries,
        data_frame_bytes=(
            int(transport["measurement_payload_bytes"])
            + int(transport["frame_overhead_bytes"])
        ),
        ack_bytes=int(transport["ack_frame_bytes"]),
    )
    payload_bytes = int(config["calibration"]["block_feedback_payload_bytes"])
    expected_feedback_per_block = expected_block_feedback_combined_bytes(
        tree,
        payload_bytes=payload_bytes,
        frame_overhead_bytes=int(transport["frame_overhead_bytes"]),
        ack_bytes=int(transport["ack_frame_bytes"]),
        max_retries=retries,
    )
    fit_steps = len(ranges["trigger_fit"]) - 1
    local_sink_index = EXPECTED_NODE_ROSTER.index(tree.root)
    fitted = {}
    for name, (kind, mode, period, age_floor, base_cap) in CANDIDATE_SPECS.items():
        fixed = (
            0.0 if period is None
            else (fit_steps // period) * expected_feedback_per_block
        )
        common = {
            "delivery_probabilities": probabilities,
            "expected_work_weights": work_weights,
            "maximum_hypotheses": int(config["calibration"]["maximum_hypotheses"]),
            "threshold_grid_quantiles": int(
                config["calibration"]["threshold_grid_quantiles"]
            ),
            "local_sink_index": local_sink_index,
        }
        if kind == "belief":
            fitted[name] = fit_receiver_belief_calibration(
                normalized, observed, ranges["trigger_fit"], model,
                trigger_calibration, tolerance, static,
                mode=mode, fixed_expected_work=fixed,
                maximum_expected_receiver_age=age_floor, **common,
            )
        elif kind == "hybrid" and period is None and age_floor is None:
            fitted[name] = fit_hybrid_receiver_calibration(
                normalized, observed, ranges["trigger_fit"], model,
                trigger_calibration, tolerance, static,
                event_threshold_multipliers=joint_price,
                base_heartbeat_max_age=base_cap, **common,
            )
        else:
            raise AssertionError("Intel receiver-belief candidate recipe changed")
    design = {
        "delivery_probabilities": list(map(float, probabilities)),
        "expected_measurement_combined_tx_rx_weights": list(map(float, work_weights)),
        "expected_feedback_combined_tx_rx_bytes_per_block": (
            expected_feedback_per_block
        ),
        "trigger_fit_steps": fit_steps,
        "joint_event_price": list(map(float, joint_price)),
        "joint_event_price_sha256": hashlib.sha256(json.dumps(
            list(map(float, joint_price)), separators=(",", ":")
        ).encode()).hexdigest(),
        "calibrations": {name: asdict(row) for name, row in fitted.items()},
    }
    return fitted, design


def _candidate_row(
    *,
    name: str,
    fitted,
    values: np.ndarray,
    observed: np.ndarray,
    indices: Sequence[int],
    model,
    trigger_calibration,
    tolerance,
    tree,
    availability: np.ndarray,
    probabilities: Sequence[float],
    transport: Mapping[str, object],
    transport_seed: int,
    outcome_namespace: str,
    block_steps: int,
    phase: str,
    tolerances: Sequence[object],
    primary_id: str,
    joint_price: np.ndarray,
) -> dict[str, object]:
    kind, mode, period, age_floor, base_cap = CANDIDATE_SPECS[name]
    mechanism = ReceiverBeliefMechanism(
        name, mode, fitted.threshold, fitted.maximum_hypotheses,
        period, age_floor,
    )
    run = run_receiver_belief_mechanism(
        raw_values=values,
        observed=observed,
        indices=indices,
        model=model,
        calibration=trigger_calibration,
        tolerance=tolerance,
        tree=tree,
        node_ids=EXPECTED_NODE_ROSTER,
        fit_availability=availability,
        delivery_probabilities=probabilities,
        mechanism=mechanism,
        transport_seed=int(transport_seed),
        outcome_namespace=outcome_namespace,
        transport=transport,
        metric_block_steps=block_steps,
        base_event_threshold_multipliers=(
            joint_price if kind == "hybrid" else None
        ),
        base_heartbeat_max_age=base_cap,
    )
    task = score_target_view(
        run.decoded, values, observed, observed, model, block_steps=block_steps
    )
    material = material_error_age_metrics(
        run.decoded, values, observed, model, tolerances, block_steps=block_steps
    )
    if not math.isclose(
        float(task["normalized_mse"]), float(run.summary["full_mse"]),
        rel_tol=1e-12, abs_tol=1e-15,
    ):
        raise AssertionError("Intel receiver-belief task score changed")
    task_network = _compact_summary(run.summary)
    network = task_network["network"]
    network["measurement_requested_network_reports"] = run.summary["network"]["measurement_requested_network_reports"]
    network["root_local_report_uses"] = run.summary["network"]["root_local_report_uses"]
    return {
        "phase": phase,
        "transport_seed": int(transport_seed),
        "mechanism": name,
        "action_sha256": run.summary["action_sha256"],
        "calibration": asdict(fitted),
        "task_network": task_network,
        "target_views": {
            RAW_VIEW: {
                "task": task,
                "material": _compact_material(material, primary_id),
            }
        },
        "receiver_belief": run.summary["receiver_belief"],
        "feedback": run.summary["network"]["feedback"],
        "row_provenance": "causal_stepwise_receiver_belief_rollout",
    }


def _control_row(
    *,
    name: str,
    trace: ActionTrace,
    values: np.ndarray,
    observed: np.ndarray,
    model,
    calibration,
    tree,
    availability: np.ndarray,
    transport: Mapping[str, object],
    transport_seed: int,
    outcome_namespace: str,
    block_steps: int,
    phase: str,
    tolerances: Sequence[object],
    primary_id: str,
) -> dict[str, object]:
    run = _run_one(
        trace, _mechanism(name), tree, values, observed, model, calibration,
        availability, transport, transport_seed, outcome_namespace, block_steps,
    )
    task = score_target_view(
        run.decoded, values, observed, observed, model, block_steps=block_steps
    )
    material = material_error_age_metrics(
        run.decoded, values, observed, model, tolerances, block_steps=block_steps
    )
    if not math.isclose(
        float(task["normalized_mse"]), float(run.summary["full_mse"]),
        rel_tol=1e-12, abs_tol=1e-15,
    ):
        raise AssertionError("Intel receiver-belief control score changed")
    task_network = _compact_summary(run.summary)
    network = task_network["network"]
    network["measurement_requested_network_reports"] = run.summary["network"]["requested_network_reports"]
    network["root_local_report_uses"] = run.summary["network"]["root_local_report_uses"]
    return {
        "phase": phase,
        "transport_seed": int(transport_seed),
        "mechanism": name,
        "action_sha256": trace.action_sha256,
        "calibration": None,
        "task_network": task_network,
        "target_views": {RAW_VIEW: {
            "task": task,
            "material": _compact_material(material, primary_id),
        }},
        "receiver_belief": None,
        "feedback": None,
        "row_provenance": "parent_verified_then_sink_local_control_rerun",
    }


def _run_horizon(
    values: np.ndarray,
    observed: np.ndarray,
    ranges: Mapping[str, np.ndarray],
    matrix,
    base_config: Mapping[str, object],
    expected_config: Mapping[str, object],
    material_config: Mapping[str, object],
    parent_horizon: Mapping[str, object],
    config: Mapping[str, object],
    *,
    minutes: int,
) -> dict[str, object]:
    model, normalized, calibration, static, diagonal_static, availability = _fit(
        values, observed, ranges, base_config
    )
    tolerances = fit_material_tolerances(
        values, observed, ranges["model_fit"],
        material_config["metric"]["tolerance_quantiles"],
    )
    primary_id = str(config["metric"]["primary_tolerance"])
    tolerance = next(row for row in tolerances if row.id == primary_id)
    tree = choose_etx_tree(
        matrix,
        min_prr=float(base_config["routing"]["minimum_directed_prr"]),
        max_hops=4,
    )
    validation = build_action_trace(
        normalized, observed, ranges["mechanism_select"], model, calibration,
        static, "event_r20", budget_count=4,
    )
    hotspot = validation_logical_transmit_hotspot(
        validation, tree, EXPECTED_NODE_ROSTER
    )
    _, fit_control_design = freshness_traces(
        normalized, observed, ranges["trigger_fit"], model, calibration, static,
        diagonal_static, tree, hotspot, expected_config,
    )
    joint_price = np.asarray(
        fit_control_design["joint_price"], dtype=np.float64
    )
    fitted, fit_design = _candidate_calibrations(
        normalized, observed, ranges, model, calibration, tolerance, static,
        joint_price,
        tree, base_config["transport"], config,
    )
    probabilities = np.asarray(
        fit_design["delivery_probabilities"], dtype=np.float64
    )
    phase_rows = {}
    control_design = {}
    for phase, seeds in (
        ("mechanism_select", DESIGN_SEEDS),
        ("consumed_audit", AUDIT_SEEDS),
    ):
        block_steps = max(
            8,
            int(round(int(config["metric"]["paired_block_hours"]) * 60 / minutes)),
        )
        traces, control_design[phase] = _control_traces(
            normalized, observed, ranges[phase], model, calibration, static,
            diagonal_static, tree, hotspot, expected_config, parent_horizon, phase,
        )
        rows = []
        for seed in seeds:
            for name in CONTROLS:
                rows.append(_control_row(
                    name=name, trace=traces[name], values=values,
                    observed=observed, model=model, calibration=calibration,
                    tree=tree, availability=availability,
                    transport=base_config["transport"], transport_seed=int(seed),
                    outcome_namespace=f"intel_event_load_feedback_v1__{minutes}min",
                    block_steps=block_steps, phase=phase, tolerances=tolerances,
                    primary_id=primary_id,
                ))
            for name in CANDIDATES:
                rows.append(_candidate_row(
                    name=name,
                    fitted=fitted[name],
                    values=values,
                    observed=observed,
                    indices=ranges[phase],
                    model=model,
                    trigger_calibration=calibration,
                    tolerance=tolerance,
                    tree=tree,
                    availability=availability,
                    probabilities=probabilities,
                    transport=base_config["transport"],
                    transport_seed=int(seed),
                    outcome_namespace=f"intel_event_load_feedback_v1__{minutes}min",
                    block_steps=block_steps,
                    phase=phase,
                    tolerances=tolerances,
                    primary_id=primary_id,
                    joint_price=joint_price,
                ))
        order = {name: index for index, name in enumerate(MECHANISMS)}
        rows.sort(key=lambda row: (int(row["transport_seed"]), order[row["mechanism"]]))
        phase_rows[phase] = rows
    design = evaluate_receiver_phase(
        phase_rows["mechanism_select"], DESIGN_SEEDS, primary_id, config
    )
    audit = evaluate_receiver_phase(
        phase_rows["consumed_audit"], AUDIT_SEEDS, primary_id, config,
        frozen_reference=design["strongest_whole_arm_reference"],
        frozen_candidate=design["frozen_selected_candidate"],
        selection_allowed=False,
    )
    return {
        "bin_minutes": minutes,
        "fit_design": fit_design,
        "control_design": control_design,
        "tolerances": [asdict(row) | {"id": row.id} for row in tolerances],
        "design_rows": phase_rows["mechanism_select"],
        "audit_rows": phase_rows["consumed_audit"],
        "design_selection": design,
        "audit_evaluation": audit,
        "selected_candidate_from_design": design["frozen_selected_candidate"],
        "supports_receiver_belief_feedback_pareto": bool(
            design["frozen_candidate_passes_this_phase"]
            and audit["frozen_candidate_passes_this_phase"]
        ),
    }


def run_intel_receiver_belief_factorial(
    readings: pd.DataFrame,
    connectivity: pd.DataFrame,
    base_config: Mapping[str, object],
    expected_config: Mapping[str, object],
    material_config: Mapping[str, object],
    parent_result: Mapping[str, object],
    config: Mapping[str, object],
) -> dict[str, object]:
    """Run the predeclared matrix on already-consumed Intel intervals."""

    if (
        parent_result.get("decision")
        != config["parent"]["decision"]
        or parent_result.get("provenance", {}).get("config_canonical_sha256")
        != config["parent"]["config_canonical_sha256"]
    ):
        raise ValueError("Intel receiver-belief parent result identity changed")
    expected = tuple(base_config["task"]["expected_node_roster"])
    matrix = parse_selected_prr_matrix(connectivity, expected)
    parent_horizons = {
        int(row["bin_minutes"]): row for row in parent_result["horizons"]
    }
    horizons = []
    for minutes in config["matrix"]["horizons_minutes"]:
        tensor = build_wall_clock_node_tensor(
            readings,
            channels=("temperature",),
            bin_minutes=int(minutes),
            plausibility_bounds={
                "temperature": tuple(base_config["task"]["plausible_range"])
            },
            node_ids=tuple(map(int, expected)),
            start=base_config["source"]["model_fit"][0],
            end=base_config["source"]["consumed_audit"][1],
        )
        cube, mask, timestamps, names, channels, metadata = tensor
        if set(names) != set(expected) or tuple(channels) != ("temperature",):
            raise ValueError("Intel receiver-belief node or channel roster changed")
        order = np.asarray([names.index(node) for node in expected], dtype=np.int64)
        ranges = {
            key: _indices(timestamps, base_config["source"][key])
            for key in RANGE_KEYS
        }
        horizon = _run_horizon(
            cube[:, order, 0], mask[:, order, 0].astype(bool), ranges, matrix,
            base_config, expected_config, material_config,
            parent_horizons[int(minutes)], config,
            minutes=int(minutes),
        )
        horizons.append({**horizon, "clock_metadata": metadata})
    rows = sum(
        len(row["design_rows"]) + len(row["audit_rows"]) for row in horizons
    )
    if rows != int(config["matrix"]["expected_rows"]):
        raise AssertionError("Intel receiver-belief matrix row count changed")
    supported = [
        row["bin_minutes"] for row in horizons
        if row["supports_receiver_belief_feedback_pareto"]
    ]
    return {
        "schema": "autorole.intel_receiver_belief_feedback_factorial_result.v1",
        "decision": (
            "INTEL_RECEIVER_BELIEF_FEEDBACK_PARETO_SUPPORTED_CONSUMED"
            if supported
            else "INTEL_RECEIVER_BELIEF_FEEDBACK_PARETO_NOT_SUPPORTED_CONSUMED"
        ),
        "supported_horizons_minutes": supported,
        "matrix_rows": rows,
        "horizons": horizons,
        "boundaries": {
            "task_and_transport_intervals_were_already_consumed": True,
            "thresholds_used_trigger_fit_budgets_without_task_labels": True,
            "feedback_expected_work_was_reserved_before_threshold_fit": True,
            "actions_were_frozen_before_same_step_transport": True,
            "block_feedback_was_visible_only_from_the_next_ordinal": True,
            "control_actions_verified_against_parent_before_sink_local_fix": True,
            "every_arm_consumed_the_already_sensed_sink_local_sample": True,
            "selection_used_mechanism_select_only": True,
            "audit_did_not_reselect_or_refit": True,
            "all_candidates_ran_in_one_predeclared_matrix": True,
            "aggregate_link_model_is_not_a_native_packet_trace": True,
            "no_fresh_learner_role_energy_firmware_hardware_deployment_or_ui_claim": True,
        },
    }


__all__ = ["CANDIDATE_SPECS", "run_intel_receiver_belief_factorial"]

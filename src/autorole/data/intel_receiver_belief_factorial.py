"""Consumed Intel receiver-belief and amortized-feedback factorial."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
import math

import numpy as np
import pandas as pd

from autorole.data.intel_block_feedback import (
    expected_block_feedback_combined_bytes,
)
from autorole.data.intel_directed_link import parse_selected_prr_matrix
from autorole.data.intel_event_link_config import EXPECTED_NODE_ROSTER, RANGE_KEYS
from autorole.data.intel_event_link_frontier import _indices
from autorole.data.intel_event_link_mechanisms import choose_etx_tree
from autorole.data.intel_event_load_feedback_frontier import _fit
from autorole.data.intel_freshness_health_scoring import RAW_VIEW, score_target_view
from autorole.data.intel_material_error_age import (
    fit_material_tolerances,
    material_error_age_metrics,
)
from autorole.data.intel_material_risk_factorial import (
    _compact_material,
    _compact_summary,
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
from autorole.data.intel_receiver_belief_run import (
    ReceiverBeliefMechanism,
    run_receiver_belief_mechanism,
)
from autorole.data.intel_receiver_belief_scoring import evaluate_receiver_phase
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


CANDIDATE_SPECS = {
    CANDIDATES[0]: ("expected_state", None, None),
    CANDIDATES[1]: ("bounded_mixture", None, None),
    CANDIDATES[2]: ("bounded_mixture", 8, None),
    CANDIDATES[3]: ("bounded_mixture", 8, 16),
}


def _control_rows(
    parent_horizon: Mapping[str, object],
    phase: str,
    seeds: Sequence[int],
) -> list[dict[str, object]]:
    source_key = "design_rows" if phase == "mechanism_select" else "audit_rows"
    keyed = {
        (int(row["transport_seed"]), str(row["mechanism"])): row
        for row in parent_horizon[source_key]
        if row["mechanism"] in CONTROLS
    }
    expected = {(int(seed), name) for seed in seeds for name in CONTROLS}
    if set(keyed) != expected:
        raise ValueError("Intel receiver-belief parent control roster changed")
    return [
        {
            "phase": phase,
            "transport_seed": int(seed),
            "mechanism": name,
            "action_sha256": keyed[(int(seed), name)]["action_sha256"],
            "calibration": None,
            "task_network": keyed[(int(seed), name)]["task_network"],
            "target_views": {
                RAW_VIEW: keyed[(int(seed), name)]["target_views"][RAW_VIEW]
            },
            "receiver_belief": None,
            "row_provenance": "exact_parent_control_row_projection",
        }
        for seed in seeds for name in CONTROLS
    ]


def _candidate_calibrations(
    normalized: np.ndarray,
    observed: np.ndarray,
    ranges: Mapping[str, np.ndarray],
    model,
    trigger_calibration,
    tolerance,
    static: Sequence[int],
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
    fitted = {}
    for name, (mode, period, age_floor) in CANDIDATE_SPECS.items():
        fixed = (
            0.0 if period is None
            else (fit_steps // period) * expected_feedback_per_block
        )
        fitted[name] = fit_receiver_belief_calibration(
            normalized,
            observed,
            ranges["trigger_fit"],
            model,
            trigger_calibration,
            tolerance,
            static,
            delivery_probabilities=probabilities,
            expected_work_weights=work_weights,
            mode=mode,
            maximum_hypotheses=int(config["calibration"]["maximum_hypotheses"]),
            threshold_grid_quantiles=int(
                config["calibration"]["threshold_grid_quantiles"]
            ),
            fixed_expected_work=fixed,
            maximum_expected_receiver_age=age_floor,
        )
    design = {
        "delivery_probabilities": list(map(float, probabilities)),
        "expected_measurement_combined_tx_rx_weights": list(map(float, work_weights)),
        "expected_feedback_combined_tx_rx_bytes_per_block": (
            expected_feedback_per_block
        ),
        "trigger_fit_steps": fit_steps,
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
) -> dict[str, object]:
    mode, period, age_floor = CANDIDATE_SPECS[name]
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
    return {
        "phase": phase,
        "transport_seed": int(transport_seed),
        "mechanism": name,
        "action_sha256": run.summary["action_sha256"],
        "calibration": asdict(fitted),
        "task_network": _compact_summary(run.summary),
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


def _run_horizon(
    values: np.ndarray,
    observed: np.ndarray,
    ranges: Mapping[str, np.ndarray],
    matrix,
    base_config: Mapping[str, object],
    material_config: Mapping[str, object],
    parent_horizon: Mapping[str, object],
    config: Mapping[str, object],
    *,
    minutes: int,
) -> dict[str, object]:
    model, normalized, calibration, static, _, availability = _fit(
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
    fitted, fit_design = _candidate_calibrations(
        normalized, observed, ranges, model, calibration, tolerance, static,
        tree, base_config["transport"], config,
    )
    probabilities = np.asarray(
        fit_design["delivery_probabilities"], dtype=np.float64
    )
    phase_rows = {}
    for phase, seeds in (
        ("mechanism_select", DESIGN_SEEDS),
        ("consumed_audit", AUDIT_SEEDS),
    ):
        block_steps = max(
            8,
            int(round(int(config["metric"]["paired_block_hours"]) * 60 / minutes)),
        )
        rows = _control_rows(parent_horizon, phase, seeds)
        for seed in seeds:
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
            base_config, material_config, parent_horizons[int(minutes)], config,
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
            "controls_are_exact_projections_of_the_retained_parent_rows": True,
            "selection_used_mechanism_select_only": True,
            "audit_did_not_reselect_or_refit": True,
            "all_candidates_ran_in_one_predeclared_matrix": True,
            "aggregate_link_model_is_not_a_native_packet_trace": True,
            "no_fresh_learner_role_energy_firmware_hardware_deployment_or_ui_claim": True,
        },
    }


__all__ = ["CANDIDATE_SPECS", "run_intel_receiver_belief_factorial"]

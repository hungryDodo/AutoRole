"""Parallel consumed-Intel targeted material-risk safety experiment."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
import hashlib
import json
import math

import numpy as np
import pandas as pd

from autorole.data.intel_directed_link import parse_selected_prr_matrix
from autorole.data.intel_event_attribution import build_action_trace
from autorole.data.intel_event_expected_value_frontier import _run_one
from autorole.data.intel_event_link_config import EXPECTED_NODE_ROSTER, RANGE_KEYS
from autorole.data.intel_event_link_frontier import _indices
from autorole.data.intel_event_link_mechanisms import LinkMechanism, choose_etx_tree
from autorole.data.intel_event_load_feedback_frontier import _fit
from autorole.data.intel_event_rate_control import validation_logical_transmit_hotspot
from autorole.data.intel_freshness_health_factorial import _build_traces as freshness_traces
from autorole.data.intel_freshness_health_scoring import (
    HEALTHY_VIEW,
    RAW_VIEW,
    build_target_masks,
    compare_arms,
    score_target_view,
)
from autorole.data.intel_material_error_age import (
    fit_material_tolerances,
    material_error_age_metrics,
)
from autorole.data.intel_material_error_age_development import (
    _compact_material,
    _compact_summary,
)
from autorole.data.intel_material_risk_policy import (
    build_material_risk_action,
    fit_material_risk_calibration,
    static_path_work_weights,
)
from autorole.data.intel_material_risk_safety_config import (
    CANDIDATES,
    CONTROLS,
    MECHANISMS,
    PERIODIC,
    RISK_MODES,
)
from autorole.data.intel_material_risk_scoring import evaluate_risk_phase
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


MODE_BY_CANDIDATE = dict(zip(CANDIDATES, RISK_MODES))


def _mechanism(name: str) -> LinkMechanism:
    if name not in MECHANISMS:
        raise ValueError("Intel material-risk mechanism is unknown")
    source = "periodic_k4" if name == PERIODIC else "event_r20"
    return LinkMechanism(
        name, source, "diagonal", "received", 1,
        False, False, True, "deployable_sensitivity",
    )


def _verify_parent_controls(
    parent_horizon: Mapping[str, object],
    phase: str,
    traces: Mapping[str, object],
) -> None:
    key = "design_rows" if phase == "mechanism_select" else "audit_rows"
    parent = {
        str(row["mechanism"]): str(row["action_sha256"])
        for row in parent_horizon[key]
        if row["mechanism"] in CONTROLS
    }
    if set(parent) != set(CONTROLS) or any(
        parent[name] != traces[name].action_sha256 for name in CONTROLS
    ):
        raise RuntimeError("Intel material-risk control trace differs from retained parent")


def _risk_fit(
    normalized: np.ndarray,
    observed: np.ndarray,
    ranges: Mapping[str, np.ndarray],
    model,
    calibration,
    tolerance,
    static: tuple[int, ...],
    diagonal_static: tuple[int, ...],
    tree,
    hotspot,
    expected_config: Mapping[str, object],
    config: Mapping[str, object],
):
    _, fit_design = freshness_traces(
        normalized, observed, ranges["trigger_fit"], model, calibration, static,
        diagonal_static, tree, hotspot, expected_config,
    )
    joint_price = np.asarray(fit_design["joint_price"], dtype=np.float64)
    path_weights = static_path_work_weights(tree, EXPECTED_NODE_ROSTER)
    fitted = {
        mode: fit_material_risk_calibration(
            normalized, observed, ranges["trigger_fit"], model, calibration,
            tolerance, static, joint_price=joint_price,
            path_weights=path_weights, mode=mode,
            threshold_grid_quantiles=int(config["risk_fit"]["threshold_grid_quantiles"]),
        )
        for mode in RISK_MODES
    }
    return fitted, joint_price, path_weights


def _phase_traces(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: np.ndarray,
    model,
    calibration,
    tolerance,
    static: tuple[int, ...],
    diagonal_static: tuple[int, ...],
    tree,
    hotspot,
    expected_config: Mapping[str, object],
    fitted: Mapping[str, object],
    expected_joint_price: np.ndarray,
    path_weights: np.ndarray,
) -> tuple[dict[str, object], dict[str, object]]:
    parent, design = freshness_traces(
        normalized, observed, indices, model, calibration, static,
        diagonal_static, tree, hotspot, expected_config,
    )
    joint_price = np.asarray(design["joint_price"], dtype=np.float64)
    if not np.array_equal(joint_price, expected_joint_price):
        raise AssertionError("Intel material-risk static joint price changed by phase")
    actions = {
        name: build_material_risk_action(
            normalized, observed, indices, model, calibration, tolerance,
            joint_price=joint_price, path_weights=path_weights,
            mode=MODE_BY_CANDIDATE[name],
            threshold=fitted[MODE_BY_CANDIDATE[name]].threshold,
        )
        for name in CANDIDATES
    }
    traces = {
        **{name: parent[name] for name in CONTROLS},
        **{name: actions[name].trace for name in CANDIDATES},
    }
    if tuple(traces) != MECHANISMS:
        raise AssertionError("Intel material-risk mechanism order changed")
    document = {
        "joint_price": list(map(float, joint_price)),
        "static_path_work_weights": list(map(float, path_weights)),
        "actions": {
            name: {
                "action_sha256": traces[name].action_sha256,
                "reports": traces[name].reports,
                "sensing_ops": traces[name].sensing_ops,
                "risk_mode": MODE_BY_CANDIDATE.get(name),
                "risk_threshold": (
                    fitted[MODE_BY_CANDIDATE[name]].threshold
                    if name in CANDIDATES else None
                ),
                "safety_override_reports": (
                    actions[name].safety_override_reports if name in CANDIDATES else 0
                ),
            }
            for name in MECHANISMS
        },
    }
    return traces, document


def _run_horizon(
    values: np.ndarray,
    observed: np.ndarray,
    voltage: np.ndarray,
    voltage_observed: np.ndarray,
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
        matrix, min_prr=float(base_config["routing"]["minimum_directed_prr"]),
        max_hops=4,
    )
    validation = build_action_trace(
        normalized, observed, ranges["mechanism_select"], model, calibration,
        static, "event_r20", budget_count=4,
    )
    hotspot = validation_logical_transmit_hotspot(
        validation, tree, EXPECTED_NODE_ROSTER
    )
    fitted, joint_price, path_weights = _risk_fit(
        normalized, observed, ranges, model, calibration, tolerance, static,
        diagonal_static, tree, hotspot, expected_config, config,
    )
    masks = build_target_masks(
        observed, voltage, voltage_observed,
        minimum_voltage=float(config["target_views"]["health_minimum_V"]),
    )
    phase_rows: dict[str, list[dict[str, object]]] = {}
    action_design = {}
    for phase, seeds in (
        ("mechanism_select", expected_config["transport_outcomes"]["design_seeds"]),
        ("consumed_audit", expected_config["transport_outcomes"]["sealed_confirmation_seeds"]),
    ):
        traces, design = _phase_traces(
            normalized, observed, ranges[phase], model, calibration, tolerance,
            static, diagonal_static, tree, hotspot, expected_config, fitted,
            joint_price, path_weights,
        )
        _verify_parent_controls(parent_horizon, phase, traces)
        action_design[phase] = design
        block_steps = max(
            8, int(round(int(config["metric"]["paired_block_hours"]) * 60 / minutes))
        )
        rows = []
        for seed in seeds:
            for name in MECHANISMS:
                run = _run_one(
                    traces[name], _mechanism(name), tree, values, observed, model,
                    calibration, availability, base_config["transport"], int(seed),
                    f"intel_event_load_feedback_v1__{minutes}min", block_steps,
                )
                views = {}
                for view, target_mask in masks.items():
                    task = score_target_view(
                        run.decoded, values, observed, target_mask, model,
                        block_steps=block_steps,
                    )
                    material = material_error_age_metrics(
                        run.decoded, values, target_mask, model, tolerances,
                        block_steps=block_steps,
                    )
                    views[view] = {
                        "task": task,
                        "material": _compact_material(material, primary_id),
                    }
                raw_task = views[RAW_VIEW]["task"]
                if not math.isclose(
                    float(raw_task["normalized_mse"]), float(run.summary["full_mse"]),
                    rel_tol=1e-12, abs_tol=1e-15,
                ):
                    raise AssertionError("Intel material-risk raw target score changed")
                rows.append({
                    "phase": phase,
                    "transport_seed": int(seed),
                    "mechanism": name,
                    "action_sha256": traces[name].action_sha256,
                    "risk_mode": MODE_BY_CANDIDATE.get(name),
                    "risk_threshold": (
                        fitted[MODE_BY_CANDIDATE[name]].threshold
                        if name in CANDIDATES else None
                    ),
                    "task_network": _compact_summary(run.summary),
                    "target_views": views,
                })
        phase_rows[phase] = rows
    design = evaluate_risk_phase(
        phase_rows["mechanism_select"],
        expected_config["transport_outcomes"]["design_seeds"], primary_id, config,
    )
    selected = design["frozen_selected_candidate"]
    audit = evaluate_risk_phase(
        phase_rows["consumed_audit"],
        expected_config["transport_outcomes"]["sealed_confirmation_seeds"],
        primary_id, config, frozen_candidate=selected,
    )
    health = {
        name: compare_arms(
            phase_rows["consumed_audit"], name, PERIODIC,
            expected_config["transport_outcomes"]["sealed_confirmation_seeds"],
            HEALTHY_VIEW, primary_id, config,
        )
        for name in CANDIDATES
    }
    return {
        "bin_minutes": minutes,
        "tolerances": [
            {"id": row.id, "quantile": row.quantile, "value_c": row.value_c,
             "fit_pairs": row.fit_pairs}
            for row in tolerances
        ],
        "risk_fit": {
            "interval": "trigger_fit",
            "calibrations": {mode: asdict(fitted[mode]) for mode in RISK_MODES},
            "joint_price": list(map(float, joint_price)),
            "static_path_work_weights": list(map(float, path_weights)),
            "static_path_work_sha256": hashlib.sha256(json.dumps(
                list(map(float, path_weights)), separators=(",", ":")
            ).encode()).hexdigest(),
        },
        "target_mask_counts": {
            phase: {view: int(mask[ranges[phase][1:]].sum()) for view, mask in masks.items()}
            for phase in ("mechanism_select", "consumed_audit")
        },
        "action_design": action_design,
        "design_rows": phase_rows["mechanism_select"],
        "audit_rows": phase_rows["consumed_audit"],
        "design_selection": design,
        "audit_evaluation": audit,
        "healthy_audit_comparisons_vs_periodic": health,
        "selected_candidate_from_design": selected,
        "supports_targeted_material_risk_pareto": bool(
            selected is not None and audit["frozen_candidate_passes_this_phase"]
        ),
    }


def run_intel_material_risk_factorial(
    readings: pd.DataFrame,
    connectivity: pd.DataFrame,
    base_config: Mapping[str, object],
    expected_config: Mapping[str, object],
    material_config: Mapping[str, object],
    freshness_config: Mapping[str, object],
    freshness_result: Mapping[str, object],
    config: Mapping[str, object],
) -> dict[str, object]:
    """Execute the bounded targeted-risk successor on already-consumed intervals."""

    if (
        freshness_result.get("decision")
        != "INTEL_FRESHNESS_PATH_PRICE_PARETO_NOT_SUPPORTED_CONSUMED"
        or freshness_result.get("provenance", {}).get("config_canonical_sha256")
        != config["parent"]["config_canonical_sha256"]
        or freshness_result.get("config", {}).get("id") != freshness_config.get("id")
    ):
        raise ValueError("Intel material-risk retained parent identity changed")
    expected = tuple(base_config["task"]["expected_node_roster"])
    matrix = parse_selected_prr_matrix(connectivity, expected)
    parent_horizons = {
        int(row["bin_minutes"]): row for row in freshness_result["horizons"]
    }
    horizons = []
    for minutes in config["matrix"]["horizons_minutes"]:
        tensor = build_wall_clock_node_tensor(
            readings, channels=("temperature", "voltage"), bin_minutes=int(minutes),
            plausibility_bounds={
                "temperature": tuple(base_config["task"]["plausible_range"]),
                "voltage": (2.0, 3.0),
            },
            node_ids=tuple(map(int, expected)),
            start=base_config["source"]["model_fit"][0],
            end=base_config["source"]["consumed_audit"][1],
        )
        cube, mask, timestamps, names, channels, metadata = tensor
        if set(names) != set(expected) or tuple(channels) != ("temperature", "voltage"):
            raise ValueError("Intel material-risk node or channel roster changed")
        order = np.asarray([names.index(node) for node in expected], dtype=np.int64)
        ranges = {
            key: _indices(timestamps, base_config["source"][key]) for key in RANGE_KEYS
        }
        horizon = _run_horizon(
            cube[:, order, 0], mask[:, order, 0].astype(bool),
            cube[:, order, 1], mask[:, order, 1].astype(bool), ranges, matrix,
            base_config, expected_config, material_config,
            parent_horizons[int(minutes)], config, minutes=int(minutes),
        )
        horizons.append({**horizon, "clock_metadata": metadata})
    rows = sum(len(row["design_rows"]) + len(row["audit_rows"]) for row in horizons)
    if rows != int(config["matrix"]["expected_rows"]):
        raise AssertionError("Intel material-risk matrix row count changed")
    supported = [
        row["bin_minutes"] for row in horizons
        if row["supports_targeted_material_risk_pareto"]
    ]
    return {
        "schema": "autorole.intel_material_risk_safety_factorial_result.v1",
        "decision": (
            "INTEL_TARGETED_MATERIAL_RISK_PARETO_SUPPORTED_CONSUMED"
            if supported else "INTEL_TARGETED_MATERIAL_RISK_PARETO_NOT_SUPPORTED_CONSUMED"
        ),
        "supported_horizons_minutes": supported,
        "matrix_rows": rows,
        "horizons": horizons,
        "boundaries": {
            "task_and_transport_outcomes_were_already_consumed": True,
            "risk_thresholds_used_trigger_fit_budget_only": True,
            "no_task_label_was_used_to_fit_risk_thresholds": True,
            "selection_used_mechanism_select_only": True,
            "audit_did_not_reselect_or_refit": True,
            "all_mechanisms_ran_in_one_parallel_predeclared_matrix": True,
            "voltage_health_remained_evaluator_only": True,
            "aggregate_link_model_is_not_a_native_packet_trace": True,
            "no_fresh_learner_role_energy_firmware_hardware_deployment_or_ui_claim": True,
        },
    }


__all__ = ["MODE_BY_CANDIDATE", "run_intel_material_risk_factorial"]

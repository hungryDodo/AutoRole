"""Parallel consumed-Intel freshness, path-price, and health-target factorial."""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np
import pandas as pd

from autorole.data.intel_directed_link import parse_selected_prr_matrix
from autorole.data.intel_event_attribution import build_action_trace
from autorole.data.intel_event_expected_value_frontier import _action_traces, _run_one
from autorole.data.intel_event_link_config import EXPECTED_NODE_ROSTER, RANGE_KEYS
from autorole.data.intel_event_link_frontier import _indices
from autorole.data.intel_event_link_mechanisms import LinkMechanism, choose_etx_tree
from autorole.data.intel_event_load_feedback_frontier import _fit
from autorole.data.intel_event_rate_control import validation_logical_transmit_hotspot
from autorole.data.intel_freshness_health_config import (
    MECHANISMS,
    PATH_PRICE_CANDIDATES,
    PERIODIC,
    UNIFORM_CANDIDATES,
)
from autorole.data.intel_freshness_health_scoring import (
    HEALTHY_VIEW,
    RAW_VIEW,
    build_target_masks,
    compare_arms,
    evaluate_phase,
    score_target_view,
)
from autorole.data.intel_material_error_age import (
    MaterialTolerance,
    fit_material_tolerances,
    material_error_age_metrics,
)
from autorole.data.intel_material_error_age_development import (
    _compact_material,
    _compact_summary,
)
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


CAP_BY_MECHANISM = {
    PERIODIC: None,
    UNIFORM_CANDIDATES[0]: None,
    UNIFORM_CANDIDATES[1]: 4,
    UNIFORM_CANDIDATES[2]: 8,
    UNIFORM_CANDIDATES[3]: 12,
    PATH_PRICE_CANDIDATES[0]: None,
    PATH_PRICE_CANDIDATES[1]: 4,
    PATH_PRICE_CANDIDATES[2]: 8,
    PATH_PRICE_CANDIDATES[3]: 12,
}
PARENT_ACTION_NAMES = {
    PERIODIC: PERIODIC,
    UNIFORM_CANDIDATES[0]: "event_r20_base__diagonal",
    UNIFORM_CANDIDATES[1]: "event_r20_attempt_h4_work_negative__diagonal",
    PATH_PRICE_CANDIDATES[0]: "event_r20_joint_expected_value__diagonal",
}


def _mechanism(name: str) -> LinkMechanism:
    if name not in MECHANISMS:
        raise ValueError("Intel freshness-health mechanism is unknown")
    source = "periodic_k4" if name == PERIODIC else "event_r20"
    return LinkMechanism(
        name, source, "diagonal", "received", 1, False, False, True,
        "deployable_sensitivity",
    )


def _build_traces(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: np.ndarray,
    model,
    calibration,
    static: tuple[int, ...],
    diagonal_static: tuple[int, ...],
    tree,
    hotspot,
    parent_config: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    parent, document = _action_traces(
        normalized, observed, indices, model, calibration, static,
        diagonal_static, tree, hotspot, parent_config,
    )
    joint_price = np.asarray(document["joint_price"], dtype=np.float64)
    traces = {
        PERIODIC: parent[PERIODIC],
        UNIFORM_CANDIDATES[0]: parent[UNIFORM_CANDIDATES[0]],
        UNIFORM_CANDIDATES[1]: parent[UNIFORM_CANDIDATES[1]],
        PATH_PRICE_CANDIDATES[0]: parent[PATH_PRICE_CANDIDATES[0]],
    }
    for name, cap in zip(UNIFORM_CANDIDATES[2:], (8, 12)):
        traces[name] = build_action_trace(
            normalized, observed, indices, model, calibration, static,
            "event_r20", budget_count=4, heartbeat_max_age=cap,
        )
    for name, cap in zip(PATH_PRICE_CANDIDATES[1:], (4, 8, 12)):
        traces[name] = build_action_trace(
            normalized, observed, indices, model, calibration, static,
            "event_r20", budget_count=4, heartbeat_max_age=cap,
            event_threshold_multipliers=joint_price,
        )
    ordered = {name: traces[name] for name in MECHANISMS}
    return ordered, {
        "joint_price": list(map(float, joint_price)),
        "actions": {
            name: {
                "freshness_cap_steps": CAP_BY_MECHANISM[name],
                "action_sha256": ordered[name].action_sha256,
                "reports": ordered[name].reports,
                "sensing_ops": ordered[name].sensing_ops,
            }
            for name in MECHANISMS
        },
    }


def _verify_parent_actions(
    parent_horizon: Mapping[str, object], phase: str, traces: Mapping[str, object]
) -> None:
    key = "design_rows" if phase == "mechanism_select" else "audit_rows"
    rows = parent_horizon[key]
    for current, parent_name in PARENT_ACTION_NAMES.items():
        expected = {
            str(row["action_sha256"])
            for row in rows if row["mechanism"] == parent_name
        }
        if expected != {traces[current].action_sha256}:
            raise RuntimeError("Intel freshness-health trace differs from retained parent")


def _run_horizon(
    values: np.ndarray, observed: np.ndarray, voltage: np.ndarray,
    voltage_observed: np.ndarray, ranges: Mapping[str, np.ndarray], matrix,
    base_config: Mapping[str, object], expected_config: Mapping[str, object],
    material_config: Mapping[str, object], parent_horizon: Mapping[str, object],
    config: Mapping[str, object], *, minutes: int,
) -> dict[str, object]:
    model, normalized, calibration, static, diagonal_static, availability = _fit(
        values, observed, ranges, base_config
    )
    tolerances = fit_material_tolerances(
        values, observed, ranges["model_fit"],
        material_config["metric"]["tolerance_quantiles"],
    )
    primary_id = str(config["metric"]["primary_tolerance"])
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
        traces, design = _build_traces(
            normalized, observed, ranges[phase], model, calibration, static,
            diagonal_static, tree, hotspot, expected_config,
        )
        _verify_parent_actions(parent_horizon, phase, traces)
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
                    rel_tol=1.0e-12, abs_tol=1.0e-15,
                ) or not math.isclose(
                    float(raw_task["native_rmse_c"]), float(run.summary["native_rmse"]),
                    rel_tol=1.0e-12, abs_tol=1.0e-15,
                ):
                    raise AssertionError("Intel freshness-health raw target score changed")
                rows.append({
                    "phase": phase,
                    "transport_seed": int(seed),
                    "mechanism": name,
                    "freshness_cap_steps": CAP_BY_MECHANISM[name],
                    "action_sha256": traces[name].action_sha256,
                    "task_network": _compact_summary(run.summary),
                    "target_views": views,
                })
        phase_rows[phase] = rows
    design = evaluate_phase(
        phase_rows["mechanism_select"],
        expected_config["transport_outcomes"]["design_seeds"], primary_id, config,
    )
    audit = evaluate_phase(
        phase_rows["consumed_audit"],
        expected_config["transport_outcomes"]["sealed_confirmation_seeds"],
        primary_id, config,
        selected_uniform=design["selected_uniform_reference"],
    )
    selected = design["selected_path_price_candidate"]
    selected_audit = (
        audit["path_price_qualifications"][selected] if selected is not None else None
    )
    health_comparisons = {
        name: compare_arms(
            phase_rows["consumed_audit"], name, PERIODIC,
            expected_config["transport_outcomes"]["sealed_confirmation_seeds"],
            HEALTHY_VIEW, primary_id, config,
        )
        for name in PATH_PRICE_CANDIDATES
    }
    gain_shifts = {
        name: (
            float(health_comparisons[name]["primary"]["relative_age_weighted_excess_gain"])
            - float(audit["comparisons_vs_periodic"][name]["primary"]["relative_age_weighted_excess_gain"])
        )
        for name in PATH_PRICE_CANDIDATES
    }
    return {
        "bin_minutes": minutes,
        "tolerances": [
            {"id": row.id, "quantile": row.quantile, "value_c": row.value_c,
             "fit_pairs": row.fit_pairs}
            for row in tolerances
        ],
        "target_mask_counts": {
            phase: {
                view: int(mask[ranges[phase][1:]].sum())
                for view, mask in masks.items()
            }
            for phase in ("mechanism_select", "consumed_audit")
        },
        "action_design": action_design,
        "design_rows": phase_rows["mechanism_select"],
        "audit_rows": phase_rows["consumed_audit"],
        "design_selection": design,
        "audit_evaluation": audit,
        "health_localization": {
            "healthy_comparisons_vs_periodic": health_comparisons,
            "primary_gain_shifts": gain_shifts,
            "no_cap_localizes_tail": gain_shifts[PATH_PRICE_CANDIDATES[0]]
            >= float(config["decision"]["health_localization_minimum_gain_shift"]),
        },
        "selected_candidate_from_design": selected,
        "selected_candidate_audit_checks": selected_audit,
        "supports_freshness_path_price_pareto": bool(
            selected is not None and selected_audit is not None and selected_audit["passes"]
        ),
    }


def run_intel_freshness_health_factorial(
    readings: pd.DataFrame,
    connectivity: pd.DataFrame,
    base_config: Mapping[str, object],
    expected_config: Mapping[str, object],
    material_config: Mapping[str, object],
    material_result: Mapping[str, object],
    config: Mapping[str, object],
) -> dict[str, object]:
    """Execute the frozen parallel matrix on already-consumed Intel intervals."""

    if (
        material_result.get("decision")
        != "INTEL_MATERIAL_ERROR_AGE_NOT_SUPPORTED_CONSUMED"
        or material_result.get("provenance", {}).get("config_canonical_sha256")
        != config["parent"]["config_canonical_sha256"]
    ):
        raise ValueError("Intel freshness-health retained parent identity changed")
    expected = tuple(base_config["task"]["expected_node_roster"])
    matrix = parse_selected_prr_matrix(connectivity, expected)
    parent_horizons = {
        int(row["bin_minutes"]): row for row in material_result["horizons"]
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
            raise ValueError("Intel freshness-health node or channel roster changed")
        order = np.asarray([names.index(node) for node in expected], dtype=np.int64)
        ranges = {
            key: _indices(timestamps, base_config["source"][key]) for key in RANGE_KEYS
        }
        row = _run_horizon(
            cube[:, order, 0], mask[:, order, 0].astype(bool),
            cube[:, order, 1], mask[:, order, 1].astype(bool), ranges, matrix,
            base_config, expected_config, material_config,
            parent_horizons[int(minutes)], config, minutes=int(minutes),
        )
        horizons.append({**row, "clock_metadata": metadata})
    rows = sum(len(row["design_rows"]) + len(row["audit_rows"]) for row in horizons)
    if rows != int(config["matrix"]["expected_rows"]):
        raise AssertionError("Intel freshness-health matrix row count changed")
    supported = [
        row["bin_minutes"] for row in horizons
        if row["supports_freshness_path_price_pareto"]
    ]
    return {
        "schema": "autorole.intel_freshness_health_factorial_result.v1",
        "decision": (
            "INTEL_FRESHNESS_PATH_PRICE_PARETO_SUPPORTED_CONSUMED"
            if supported else "INTEL_FRESHNESS_PATH_PRICE_PARETO_NOT_SUPPORTED_CONSUMED"
        ),
        "supported_horizons_minutes": supported,
        "matrix_rows": rows,
        "horizons": horizons,
        "boundaries": {
            "task_and_transport_outcomes_were_already_consumed": True,
            "all_caps_ran_in_one_parallel_predeclared_matrix": True,
            "selection_used_mechanism_select_only": True,
            "audit_did_not_reselect_the_cap": True,
            "voltage_health_was_a_common_evaluator_only_target_mask": True,
            "same_action_transport_and_prediction_served_both_target_views": True,
            "aggregate_link_model_is_not_a_native_packet_trace": True,
            "no_fresh_learner_role_energy_firmware_hardware_deployment_or_ui_claim": True,
        },
    }


__all__ = [
    "CAP_BY_MECHANISM", "HEALTHY_VIEW", "RAW_VIEW", "build_target_masks",
    "run_intel_freshness_health_factorial", "score_target_view",
]

"""No-refit onset-phase audit for the fit-selected spatial reporter lease."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_finite_hop import (
    _attach_protocol,
    _evaluate,
    _zero_work,
    validate_finite_hop_config,
)
from autorole.data.spatial_event_protocols import one_byte_scores
from autorole.data.spatial_event_reporter_lease import (
    _cell_assets,
    _protocol,
    _relative_gain,
    _validate_source,
    validate_reporter_lease_config,
)
from autorole.data.spatial_event_task import PreparedSpatialSource, generate_event_plan


PHASE_ARMS = (
    "static_fit", "round_robin", "cadence_1_spatial_moment_tree",
    "cadence_8_spatial_moment_tree", "cadence_8_routed_individual_tracker",
    "cadence_8_exact_tree_topk", "cadence_8_wrong_coordinate_moment_tree",
    "cadence_8_fixed_sentinel_tracker",
)


def validate_reporter_lease_phase_config(config: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(config)
    required = ("parent_lease", "phase_audit", "arms", "metric", "phase_gate", "boundaries")
    if (
        value.get("schema") != "autorole.spatial-event-reporter-lease-phase-pilot.v1"
        or value.get("task_id")
        != "native-freiburg-moving-gaussian-reporter-lease-phase-sensitivity-v1"
        or any(not isinstance(value.get(name), Mapping) for name in required)
    ):
        raise ValueError("reporter-lease phase schema, task, or sections changed")
    parent = value["parent_lease"]
    expected_parent = {
        "config_path": "configs/tasks/spatial_event_reporter_lease_pilot.yaml",
        "config_sha256": "13f81087f5b991e1fb4c353f4d09e2e2c7959cf138567b1cce39857394e4ab02",
        "result_path": "outputs/p1r_spatial/spatial_event_reporter_lease_pilot_v1.json",
        "result_sha256": "f6b596d5642871cd8a2290f5d0fa219523c27dd1e65c52f060159146722393b5",
        "evidence_id": "autorole-p1r-spatial-event-reporter-lease-v1-20260902",
        "selected_cadence": 8, "original_first_start_step": 16,
        "original_duration_steps": 16, "original_period_steps": 64,
    }
    if any(parent.get(name) != expected for name, expected in expected_parent.items()):
        raise ValueError("reporter-lease phase parent identity changed")
    audit = value["phase_audit"]
    expected_cells = [
        {"density": "native_full", "budget_id": "fixed_k_4", "expected_k": 4},
        {"density": "native_full", "budget_id": "fixed_fraction_20pct", "expected_k": 8},
        {"density": "geometry_farthest_half", "budget_id": "fixed_k_4", "expected_k": 4},
    ]
    if (
        tuple(audit.get("offsets", ())) != tuple(range(8))
        or tuple(audit.get("event_seeds", ()))
        != (202609223, 202609233, 202609241, 202609251, 202609263)
        or audit.get("effective_cells") != expected_cells
        or audit.get("transport_profile") != "no_loss"
        or audit.get("refit_or_reselection_permitted") is not False
        or audit.get("test_partition_used") is not False
        or int(audit.get("expected_case_groups", 0)) != 120
    ):
        raise ValueError("reporter-lease phase matrix changed")
    arms = value["arms"]
    if (
        tuple(arms.get("roster", ())) != PHASE_ARMS
        or arms.get("whole_static_reference")
        != "lower_task_loss_of_static_fit_and_round_robin"
        or arms.get("exact_topk_and_fixed_sentinel_are_strong_controls") is not True
    ):
        raise ValueError("reporter-lease phase arm representation changed")
    gate = value["phase_gate"]
    expected_gate = {
        "minimum_task_gain_vs_whole_static_reference": 0.10,
        "minimum_cadence_1_gain_retained": 0.80,
        "minimum_tx_plus_rx_frame_reduction_vs_cadence_1": 0.75,
        "minimum_passing_cells_per_seed": 2, "cells_per_seed": 3,
        "minimum_passing_seeds_per_phase": 4, "seeds_per_phase": 5,
        "minimum_passing_phases": 7, "phase_count": 8,
    }
    if (
        any(float(gate.get(name, -1)) != expected for name, expected in expected_gate.items())
        or gate.get("require_no_refit") is not True
        or gate.get("require_exact_arm_denominators_within_case") is not True
    ):
        raise ValueError("reporter-lease phase gate changed")
    metric = value["metric"]
    if (
        metric.get("task")
        != "one_minus_realized_event_mass_over_target_step_top_k_event_mass"
        or metric.get("denominator") != "every_active_target_step_within_each_phase"
        or metric.get("primary_work")
        != "total_tx_plus_rx_frame_bytes_including_data_ack_and_retries"
    ):
        raise ValueError("reporter-lease phase metric changed")
    boundaries = value["boundaries"]
    if (
        boundaries.get("development_only") is not True
        or boundaries.get("consumed_validation_replay") is not True
        or boundaries.get("synthetic_event_truth") is not True
        or boundaries.get("phase_shift_is_counterfactual") is not True
        or any(boundaries.get(name) is not False for name in (
            "native_event_claim", "measured_radio_or_energy", "learner_or_simulator_used",
            "role_necessity_claim", "firmware_or_hardware_used",
        ))
        or value.get("output_json")
        != "outputs/p1r_spatial/spatial_event_reporter_lease_phase_pilot_v1.json"
    ):
        raise ValueError("reporter-lease phase boundary or output changed")
    return value


def _arm_roster(config: Mapping[str, Any]) -> tuple[str, ...]:
    rows = config["arms"]
    if tuple(rows["roster"]) != PHASE_ARMS:
        raise ValueError("reporter-lease phase arm roster changed")
    return PHASE_ARMS


def _gate(cases: list[dict[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    gate = config["phase_gate"]
    keys = ("phase_offset", "density", "budget_id", "event_seed")
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in cases:
        grouped.setdefault(tuple(row[name] for name in keys), {})[row["arm"]] = row
    comparisons, exact_dominance = [], 0
    for key, arms in sorted(grouped.items()):
        if set(arms) != set(PHASE_ARMS):
            raise ValueError("phase case lacks a frozen arm")
        if len({row["active_target_steps"] for row in arms.values()}) != 1:
            raise ValueError("phase case arm denominators differ")
        reference = min(
            (arms[name] for name in ("static_fit", "round_robin")),
            key=lambda row: (row["mean_loss"], row["arm"]),
        )
        candidate = arms["cadence_8_spatial_moment_tree"]
        direct = arms["cadence_1_spatial_moment_tree"]
        routed = arms["cadence_8_routed_individual_tracker"]
        exact = arms["cadence_8_exact_tree_topk"]
        wrong = arms["cadence_8_wrong_coordinate_moment_tree"]
        sentinel = arms["cadence_8_fixed_sentinel_tracker"]
        total = lambda row: row["work"]["tx_frame_bytes"] + row["work"]["rx_frame_bytes"]
        gain = _relative_gain(reference["mean_loss"], candidate["mean_loss"])
        direct_gain = _relative_gain(reference["mean_loss"], direct["mean_loss"])
        exact_dominance += int(
            exact["mean_loss"] <= candidate["mean_loss"] and total(exact) <= total(candidate)
        )
        row = {
            **dict(zip(keys, key, strict=True)), "reference_arm": reference["arm"],
            "reference_loss": reference["mean_loss"], "candidate_loss": candidate["mean_loss"],
            "task_gain": gain, "cadence_1_opportunity_positive": direct_gain > 0.0,
            "cadence_1_gain_retained": gain / direct_gain if direct_gain > 0.0 else -1.0,
            "frame_reduction_vs_cadence_1": 1.0 - total(candidate) / max(total(direct), 1),
            "frame_reduction_vs_same_cadence_routed": 1.0 - total(candidate) / max(total(routed), 1),
            "gain_over_wrong_coordinates": _relative_gain(wrong["mean_loss"], candidate["mean_loss"]),
            "exact_topk_loss": exact["mean_loss"], "exact_topk_frame_bytes": total(exact),
            "sentinel_loss": sentinel["mean_loss"], "sentinel_frame_bytes": total(sentinel),
            "active_target_steps": candidate["active_target_steps"],
        }
        row["passed"] = (
            row["cadence_1_opportunity_positive"]
            and row["task_gain"] >= gate["minimum_task_gain_vs_whole_static_reference"]
            and row["cadence_1_gain_retained"] >= gate["minimum_cadence_1_gain_retained"]
            and row["frame_reduction_vs_cadence_1"]
            >= gate["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
        )
        comparisons.append(row)
    metric_names = ("task_gain", "cadence_1_gain_retained", "frame_reduction_vs_cadence_1")
    phase_rows = []
    for offset in config["phase_audit"]["offsets"]:
        seed_rows = []
        for seed in config["phase_audit"]["event_seeds"]:
            rows = [
                row for row in comparisons
                if row["phase_offset"] == offset and row["event_seed"] == seed
            ]
            if len(rows) != gate["cells_per_seed"]:
                raise ValueError("phase/seed lacks an effective cell")
            means = {name: float(np.mean([row[name] for row in rows])) for name in metric_names}
            passing_cells = sum(row["passed"] for row in rows)
            passed = (
                passing_cells >= gate["minimum_passing_cells_per_seed"]
                and means["task_gain"] >= gate["minimum_task_gain_vs_whole_static_reference"]
                and means["cadence_1_gain_retained"] >= gate["minimum_cadence_1_gain_retained"]
                and means["frame_reduction_vs_cadence_1"]
                >= gate["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
            )
            seed_rows.append({"event_seed": seed, **means, "passing_cells": passing_cells,
                              "passed": passed})
        means = {name: float(np.mean([row[name] for row in seed_rows])) for name in metric_names}
        passing_seeds = sum(row["passed"] for row in seed_rows)
        passed = (
            passing_seeds >= gate["minimum_passing_seeds_per_phase"]
            and means["task_gain"] >= gate["minimum_task_gain_vs_whole_static_reference"]
            and means["cadence_1_gain_retained"] >= gate["minimum_cadence_1_gain_retained"]
            and means["frame_reduction_vs_cadence_1"]
            >= gate["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
        )
        phase_rows.append({"phase_offset": offset, **means, "passing_seeds": passing_seeds,
                           "seed_rows": seed_rows, "passed": passed})
    passing_phases = sum(row["passed"] for row in phase_rows)
    if len(comparisons) != config["phase_audit"]["expected_case_groups"]:
        raise ValueError("phase audit comparison roster changed")
    decision = (
        "GO_PHASE_ROBUST_FIXED_REPORTER_LEASE"
        if passing_phases >= gate["minimum_passing_phases"]
        else "REJECT_PHASE_GENERAL_FIXED_LEASE_RESEARCH_EVENT_TRIGGERED_RENEWAL"
    )
    return {
        "decision": decision, "comparison_rows": comparisons, "phase_rows": phase_rows,
        "passing_phases": passing_phases, "required_passing_phases": gate["minimum_passing_phases"],
        "exact_topk_dominance_cells": exact_dominance,
        "total_comparison_cells": len(comparisons), "refit_or_reselection_used": False,
    }


def run_reporter_lease_phase_pilot(
    source: PreparedSpatialSource, config: Mapping[str, Any], lease: Mapping[str, Any],
    base: Mapping[str, Any], parent: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_reporter_lease_phase_config(config)
    lease = validate_reporter_lease_config(lease)
    base = validate_finite_hop_config(base)
    _arm_roster(config)
    _validate_source(source)
    cadence = int(config["parent_lease"]["selected_cadence"])
    event = parent["event_process"]
    if (
        int(event["first_start_step"]) != config["parent_lease"]["original_first_start_step"]
        or int(event["duration_steps"]) != config["parent_lease"]["original_duration_steps"]
        or int(event["period_steps"]) != config["parent_lease"]["original_period_steps"]
    ):
        raise ValueError("phase audit parent event schedule changed")
    fit_plans = tuple(generate_event_plan(
        source.coords_xy, len(source.native_background), source.sigma_m,
        float(base["pilot_matrix"]["amplitude_sigma"]), event, seed=int(seed),
    ) for seed in lease["cadence_fit"]["event_seeds"])
    cases, graph_rows = [], []
    for cell in config["phase_audit"]["effective_cells"]:
        roster, coords, k, tree, static, sentinels = _cell_assets(
            source, base, parent, cell, fit_plans
        )
        graph_rows.append({
            "density": cell["density"], "budget_id": cell["budget_id"], "nodes": len(roster),
            "budget_k": k, "maximum_tree_hops": tree.maximum_depth,
            "coordinate_sha256": tree.coordinate_sha256,
            "radio_graph_sha256": tree.radio_graph_sha256,
            "data_tree_sha256": tree.data_tree_sha256,
        })
        wrong = np.random.default_rng(
            int(event["wrong_coordinate_seed"]) + len(roster)
        ).permutation(len(roster))
        steps = len(source.native_background) - 1
        static_actions = tuple(static for _ in range(steps))
        round_actions = tuple(tuple(
            (step * k + offset) % len(roster) for offset in range(k)
        ) for step in range(steps))
        for offset in config["phase_audit"]["offsets"]:
            shifted_event = {**event, "first_start_step": int(event["first_start_step"]) + offset}
            for seed in config["phase_audit"]["event_seeds"]:
                plan = generate_event_plan(
                    source.coords_xy, len(source.native_background), source.sigma_m,
                    float(base["pilot_matrix"]["amplitude_sigma"]), shifted_event, seed=int(seed),
                )
                codes = one_byte_scores(
                    source.native_background[:, roster] + plan.signal[:, roster],
                    source.availability[:, roster],
                )
                identity = {
                    "source_id": "freiburg_weather", "phase_offset": offset,
                    "first_start_step": shifted_event["first_start_step"],
                    "density": cell["density"], "budget_id": cell["budget_id"],
                    "budget_k": k, "roster_nodes": len(roster), "event_seed": seed,
                    "transport_profile": "no_loss", "selected_cadence": cadence,
                }
                for arm, actions in (("static_fit", static_actions), ("round_robin", round_actions)):
                    row = _evaluate(arm, actions, actions, plan, source, roster, k)
                    row.update({
                        **identity, "admission_eligible": True, "privileged": False,
                        "work": {"low_rate_sensing_attempts": steps * len(roster),
                                 **_zero_work(len(roster))["totals"]},
                        "rich_sensing_requests": steps * k, "rich_sensing_realized": steps * k,
                        "assignment_failures": 0,
                    })
                    cases.append(row)
                dynamic = (
                    ("cadence_1_spatial_moment_tree", "cadence_1_spatial_moment_tree", 1),
                    ("cadence_8_spatial_moment_tree", "leased_spatial_moment_tree", cadence),
                    ("cadence_8_routed_individual_tracker", "leased_routed_individual_tracker", cadence),
                    ("cadence_8_exact_tree_topk", "leased_exact_tree_topk", cadence),
                    ("cadence_8_wrong_coordinate_moment_tree", "leased_wrong_coordinate_moment_tree", cadence),
                    ("cadence_8_fixed_sentinel_tracker", "leased_fixed_sentinel_tracker", cadence),
                )
                for arm, protocol_arm, arm_cadence in dynamic:
                    result = _protocol(
                        protocol_arm, codes, tree, coords, k=k, static=static,
                        sentinels=sentinels, cadence=arm_cadence, base=base, profile="no_loss",
                        seed=int(seed) + int(base["transport"]["transport_seed_offset"]), wrong=wrong,
                    )
                    row = _evaluate(
                        arm, result.requested_actions, result.realized_actions,
                        plan, source, roster, k,
                    )
                    _attach_protocol(row, result, len(roster))
                    row.update(identity)
                    cases.append(row)
    return {
        "schema": config["schema"], "task_id": config["task_id"],
        "development_only": True, "consumed_validation_replay": True,
        "test_partition_used": False, "selected_cadence": cadence,
        "phase_offsets": list(config["phase_audit"]["offsets"]),
        "refit_or_reselection_used": False, "source_calibration": source.calibration,
        "graph_layers": graph_rows, "cases": cases, "gate": _gate(cases, config),
        "boundaries": dict(config["boundaries"]),
    }


__all__ = [
    "PHASE_ARMS", "run_reporter_lease_phase_pilot", "validate_reporter_lease_phase_config",
]

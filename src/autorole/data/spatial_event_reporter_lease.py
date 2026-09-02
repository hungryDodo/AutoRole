"""Fit-only cadence selection and validation replay for persistent reporter leases."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_finite_hop import (
    _attach_protocol,
    _budget_k,
    _evaluate,
    _fit_sentinels,
    _fit_static,
    _ideal_tracker_actions,
    _zero_work,
    validate_finite_hop_config,
)
from autorole.data.spatial_event_network import build_geometry_tree
from autorole.data.spatial_event_protocols import one_byte_scores, run_protocol
from autorole.data.spatial_event_task import PreparedSpatialSource, density_rosters, generate_event_plan


LEASE_ARMS = (
    "static_fit", "round_robin", "ideal_coordinator_tracker",
    "cadence_1_spatial_moment_tree", "leased_spatial_moment_tree",
    "leased_routed_individual_tracker", "leased_exact_tree_topk",
    "leased_wrong_coordinate_moment_tree", "leased_fixed_sentinel_tracker",
)


def validate_reporter_lease_config(config: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(config)
    required = (
        "base_pilot", "cadence_fit", "validation", "lease_semantics", "arms",
        "fit_and_gate_metrics", "validation_gate", "boundaries",
    )
    if (
        value.get("schema") != "autorole.spatial-event-reporter-lease-pilot.v1"
        or value.get("task_id")
        != "native-freiburg-moving-gaussian-fit-selected-reporter-lease-v1"
        or any(not isinstance(value.get(name), Mapping) for name in required)
    ):
        raise ValueError("reporter-lease schema, task, or section roster changed")
    base = value["base_pilot"]
    if (
        base.get("path") != "configs/tasks/spatial_event_finite_hop_pilot.yaml"
        or base.get("sha256")
        != "6976f8ff425bf4dfd8f519dd00cff1076a3465cca8eda2999fdf0f4acf1a2917"
        or base.get("raw_evidence_id")
        != "autorole-p1r-spatial-event-finite-hop-v1-20260902"
        or base.get("source") != "freiburg_weather" or base.get("test_partition_used") is not False
    ):
        raise ValueError("reporter-lease base pilot identity changed")
    cells = value.get("effective_cells")
    expected_cells = [
        {"density": "native_full", "budget_id": "fixed_k_4", "expected_k": 4},
        {"density": "native_full", "budget_id": "fixed_fraction_20pct", "expected_k": 8},
        {"density": "geometry_farthest_half", "budget_id": "fixed_k_4", "expected_k": 4},
    ]
    if cells != expected_cells or "equals_fixed_k_4" not in str(value.get("excluded_alias")):
        raise ValueError("reporter-lease effective cell roster changed")
    fit = value["cadence_fit"]
    if (
        tuple(int(seed) for seed in fit.get("event_seeds", ()))
        != (202609201, 202609211, 202609219)
        or tuple(int(cadence) for cadence in fit.get("candidates", ())) != (2, 4, 8)
        or int(fit.get("reference_cadence", 0)) != 1
        or fit.get("background") != "zero_background_event_signal_only"
        or fit.get("availability") != "all_nodes_available"
        or fit.get("transport_profile") != "no_loss"
        or float(fit.get("minimum_task_gain_retained_vs_cadence_1", 0.0)) != 0.90
        or float(fit.get("minimum_tx_plus_rx_frame_reduction_vs_cadence_1", 0.0)) != 0.50
        or int(fit.get("minimum_passing_fit_seeds", 0)) != 2
        or int(fit.get("fit_seed_count", 0)) != 3
        or int(fit.get("minimum_passing_effective_cells_per_seed", 0)) != 2
        or int(fit.get("effective_cells_per_seed", 0)) != 3
        or fit.get("no_validation_outcome_used_for_selection") is not True
    ):
        raise ValueError("reporter-lease fit boundary changed")
    validation = value["validation"]
    if (
        tuple(int(seed) for seed in validation.get("event_seeds", ()))
        != (202609223, 202609233, 202609241, 202609251, 202609263)
        or validation.get("background") != "native_validation"
        or tuple(validation.get("transport_profiles", ())) != ("no_loss", "synthetic_stress")
        or validation.get("selected_cadence_is_frozen_before_validation") is not True
        or int(validation.get("maximum_effective_cells", 0)) != 30
    ):
        raise ValueError("reporter-lease validation boundary changed")
    semantics = value["lease_semantics"]
    if (
        semantics.get("renewal") != "full_replacement_at_next_decision_step"
        or "expires" not in str(semantics.get("missed_new_assignment"))
        or semantics.get("low_rate_sensing") != "all_nodes_every_step_unchanged"
        or semantics.get("unpriced_durable_state") is not False
    ):
        raise ValueError("reporter-lease state semantics changed")
    arms = value["arms"]
    if (
        arms.get("candidate") != "selected_cadence_spatial_moment_tree"
        or tuple(arms.get("matched_message_controls", ())) != (
            "selected_cadence_routed_individual_tracker",
            "selected_cadence_exact_tree_topk",
            "selected_cadence_wrong_coordinate_moment_tree",
            "selected_cadence_fixed_sentinel_tracker",
        )
        or arms.get("persistence_reference") != "cadence_1_spatial_moment_tree"
        or tuple(arms.get("task_references", ())) != ("train_static", "round_robin")
        or arms.get("diagnostic") != "ideal_coordinator_tracker"
        or arms.get("exact_topk_and_tree_aggregation_are_prior_art_controls") is not True
    ):
        raise ValueError("reporter-lease arm roster changed")
    metrics = value["fit_and_gate_metrics"]
    if (
        metrics.get("task")
        != "one_minus_realized_event_mass_over_target_step_top_k_event_mass"
        or metrics.get("communication")
        != "total_tx_plus_rx_frame_bytes_including_data_ack_and_retries"
        or tuple(metrics.get("report_phases_separately", ())) != ("uplink", "assignment")
    ):
        raise ValueError("reporter-lease metric boundary changed")
    gate = value["validation_gate"]
    expected = {
        "minimum_task_gain_vs_whole_static_reference": 0.10,
        "minimum_cadence_1_gain_retained": 0.80,
        "minimum_tx_plus_rx_frame_reduction_vs_cadence_1": 0.25,
        "minimum_gain_over_wrong_coordinates": 0.05,
    }
    if (
        gate.get("primary_profile") != "no_loss"
        or any(float(gate.get(name, -1.0)) != target for name, target in expected.items())
        or int(gate.get("minimum_passing_validation_seeds", 0)) != 4
        or int(gate.get("validation_seed_count", 0)) != 5
        or int(gate.get("minimum_passing_effective_cells_per_seed", 0)) != 2
        or int(gate.get("effective_cells_per_seed", 0)) != 3
    ):
        raise ValueError("reporter-lease validation gate changed")
    boundaries = value["boundaries"]
    if (
        boundaries.get("development_only") is not True
        or boundaries.get("consumed_validation_replay") is not True
        or boundaries.get("synthetic_event_truth") is not True
        or boundaries.get("fixed_cadence_value_is_not_autonomous_role_intelligence") is not True
        or any(boundaries.get(name) is not False for name in (
            "native_event_claim", "measured_radio_or_energy", "learner_or_CTDE_used",
            "role_necessity_claim", "simulator_firmware_or_hardware_used",
        ))
        or value.get("output_json")
        != "outputs/p1r_spatial/spatial_event_reporter_lease_pilot_v1.json"
    ):
        raise ValueError("reporter-lease boundary or output changed")
    return value


def _relative_gain(reference: float, candidate: float) -> float:
    return (reference - candidate) / max(reference, 1e-12)


def _validate_source(source: PreparedSpatialSource) -> None:
    if (
        source.source_id != "freiburg_weather" or source.channel != "Ta_deg_C"
        or source.native_background.shape != source.availability.shape
        or source.native_background.shape[1] != len(source.coords_xy)
    ):
        raise ValueError("reporter-lease pilot requires the calibrated Freiburg source")


def _cell_assets(
    source: PreparedSpatialSource, base: Mapping[str, Any], parent: Mapping[str, Any],
    cell: Mapping[str, Any], fit_plans: tuple,
):
    rosters = density_rosters(source.coords_xy)
    roster = np.asarray(rosters[str(cell["density"])], dtype=np.int64)
    coords = source.coords_xy[roster]
    k = _budget_k(parent, str(cell["budget_id"]), len(roster))
    if k != int(cell["expected_k"]):
        raise ValueError("effective lease budget alias changed")
    tree = build_geometry_tree(
        coords, neighbors=int(base["graph_layers"]["neighbors"]),
        maximum_hops=int(base["graph_layers"]["maximum_tree_hops"]),
    )
    static = _fit_static(fit_plans, roster, source.train_pair_availability_rate, k)
    sentinels = _fit_sentinels(
        fit_plans, roster, source.train_pair_availability_rate,
        max(1, int(np.ceil(0.15 * len(roster)))),
    )
    return roster, coords, k, tree, static, sentinels


def _protocol(
    arm: str, codes: np.ndarray, tree, coords: np.ndarray, *, k: int,
    static: tuple[int, ...], sentinels: tuple[int, ...], cadence: int,
    base: Mapping[str, Any], profile: str, seed: int, wrong: np.ndarray,
):
    mapping = {
        "cadence_1_spatial_moment_tree": "spatial_moment_tree",
        "leased_spatial_moment_tree": "spatial_moment_tree",
        "leased_routed_individual_tracker": "routed_individual_tracker",
        "leased_exact_tree_topk": "exact_tree_topk",
        "leased_wrong_coordinate_moment_tree": "wrong_coordinate_moment_tree",
        "leased_fixed_sentinel_tracker": "fixed_sentinel_tracker",
    }
    return run_protocol(
        mapping[arm], codes, tree, coords, k=k, static=static, sentinels=sentinels,
        trigger_code=int(base["score_codec"]["trigger_code"]),
        transport_config=base["transport"],
        loss_config=base["transport"]["profiles"][profile], seed=seed,
        wrong_coordinate_permutation=wrong, cadence=cadence,
    )


def fit_reporter_cadence(
    source: PreparedSpatialSource, config: Mapping[str, Any],
    base: Mapping[str, Any], parent: Mapping[str, Any],
) -> dict[str, Any]:
    config, base = validate_reporter_lease_config(config), validate_finite_hop_config(base)
    _validate_source(source)
    event = parent["event_process"]
    fit_plans = tuple(generate_event_plan(
        source.coords_xy, len(source.native_background), source.sigma_m,
        float(base["pilot_matrix"]["amplitude_sigma"]), event, seed=int(seed),
    ) for seed in config["cadence_fit"]["event_seeds"])
    fit_source = replace(source, availability=np.ones_like(source.availability, dtype=bool))
    rows = []
    for cell in config["effective_cells"]:
        roster, coords, k, tree, static, sentinels = _cell_assets(
            source, base, parent, cell, fit_plans
        )
        wrong = np.random.default_rng(int(event["wrong_coordinate_seed"]) + len(roster)).permutation(len(roster))
        static_actions = tuple(static for _ in range(len(source.native_background) - 1))
        for plan in fit_plans:
            codes = one_byte_scores(plan.signal[:, roster], np.ones_like(plan.signal[:, roster], dtype=bool))
            static_loss = _evaluate(
                "static_fit", static_actions, static_actions, plan, fit_source, roster, k
            )["mean_loss"]
            round_actions = tuple(tuple(
                (step * k + offset) % len(roster) for offset in range(k)
            ) for step in range(len(source.native_background) - 1))
            round_loss = _evaluate(
                "round_robin", round_actions, round_actions, plan, fit_source, roster, k
            )["mean_loss"]
            reference_arm, reference_loss = min(
                (("static_fit", static_loss), ("round_robin", round_loss)),
                key=lambda row: (row[1], row[0]),
            )
            direct = _protocol(
                "cadence_1_spatial_moment_tree", codes, tree, coords, k=k, static=static,
                sentinels=sentinels, cadence=1, base=base, profile="no_loss",
                seed=int(plan.seed) + int(base["transport"]["transport_seed_offset"]), wrong=wrong,
            )
            direct_loss = _evaluate(
                "cadence_1_spatial_moment_tree", direct.requested_actions,
                direct.realized_actions, plan, fit_source, roster, k,
            )["mean_loss"]
            direct_bytes = direct.work["totals"]["tx_frame_bytes"] + direct.work["totals"]["rx_frame_bytes"]
            for cadence in config["cadence_fit"]["candidates"]:
                candidate = _protocol(
                    "leased_spatial_moment_tree", codes, tree, coords, k=k, static=static,
                    sentinels=sentinels, cadence=int(cadence), base=base, profile="no_loss",
                    seed=int(plan.seed) + int(base["transport"]["transport_seed_offset"]), wrong=wrong,
                )
                loss = _evaluate(
                    "leased_spatial_moment_tree", candidate.requested_actions,
                    candidate.realized_actions, plan, fit_source, roster, k,
                )["mean_loss"]
                candidate_bytes = candidate.work["totals"]["tx_frame_bytes"] + candidate.work["totals"]["rx_frame_bytes"]
                direct_gain = _relative_gain(reference_loss, direct_loss)
                retained = (
                    _relative_gain(reference_loss, loss) / direct_gain
                    if direct_gain > 0.0 else -1.0
                )
                rows.append({
                    "density": cell["density"], "budget_id": cell["budget_id"],
                    "event_seed": plan.seed, "cadence": int(cadence),
                    "reference_arm": reference_arm, "reference_loss": reference_loss,
                    "static_loss": static_loss, "round_robin_loss": round_loss,
                    "direct_loss": direct_loss, "lease_loss": loss,
                    "cadence_1_opportunity_positive": direct_gain > 0.0,
                    "task_gain_retained": retained,
                    "frame_byte_reduction_vs_cadence_1": 1.0 - candidate_bytes / max(direct_bytes, 1),
                })
    candidate_rows = []
    for cadence in config["cadence_fit"]["candidates"]:
        local = [row for row in rows if row["cadence"] == cadence]
        seed_rows = []
        for seed in config["cadence_fit"]["event_seeds"]:
            seed_local = [row for row in local if row["event_seed"] == seed]
            if len(seed_local) != config["cadence_fit"]["effective_cells_per_seed"]:
                raise ValueError("lease fit seed lacks an effective cell")
            passing_cells = sum(
                row["cadence_1_opportunity_positive"]
                and row["task_gain_retained"]
                >= config["cadence_fit"]["minimum_task_gain_retained_vs_cadence_1"]
                and row["frame_byte_reduction_vs_cadence_1"]
                >= config["cadence_fit"]["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
                for row in seed_local
            )
            seed_rows.append({
                "event_seed": seed,
                "mean_task_gain_retained": float(np.mean([row["task_gain_retained"] for row in seed_local])),
                "mean_frame_byte_reduction": float(np.mean([
                    row["frame_byte_reduction_vs_cadence_1"] for row in seed_local
                ])),
                "passing_cells": passing_cells,
            })
        for row in seed_rows:
            row["passed"] = (
                row["passing_cells"]
                >= config["cadence_fit"]["minimum_passing_effective_cells_per_seed"]
                and
                row["mean_task_gain_retained"]
                >= config["cadence_fit"]["minimum_task_gain_retained_vs_cadence_1"]
                and row["mean_frame_byte_reduction"]
                >= config["cadence_fit"]["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
            )
        candidate_rows.append({
            "cadence": cadence, "seed_rows": seed_rows,
            "passing_fit_seeds": sum(row["passed"] for row in seed_rows),
            "mean_task_gain_retained": float(np.mean([row["mean_task_gain_retained"] for row in seed_rows])),
            "mean_frame_byte_reduction": float(np.mean([row["mean_frame_byte_reduction"] for row in seed_rows])),
        })
    eligible = [row for row in candidate_rows if (
        row["passing_fit_seeds"] >= config["cadence_fit"]["minimum_passing_fit_seeds"]
        and row["mean_task_gain_retained"]
        >= config["cadence_fit"]["minimum_task_gain_retained_vs_cadence_1"]
        and row["mean_frame_byte_reduction"]
        >= config["cadence_fit"]["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
    )]
    return {
        "selected_cadence": max((row["cadence"] for row in eligible), default=None),
        "candidate_rows": candidate_rows, "fit_rows": rows,
        "validation_outcomes_used": False,
    }


def _validation_gate(cases: list[dict[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    gate = config["validation_gate"]
    keys = ("density", "budget_id", "transport_profile", "event_seed")
    grouped: dict[tuple, dict[str, dict[str, Any]]] = {}
    for row in cases:
        grouped.setdefault(tuple(row[name] for name in keys), {})[row["arm"]] = row
    comparisons = []
    exact_dominance = 0
    for key, arms in sorted(grouped.items()):
        if set(arms) != set(LEASE_ARMS):
            raise ValueError("lease validation case lacks a frozen arm")
        if len({row["active_target_steps"] for row in arms.values()}) != 1:
            raise ValueError("lease validation arm denominators differ")
        reference = min(
            (arms[name] for name in ("static_fit", "round_robin")),
            key=lambda row: (row["mean_loss"], row["arm"]),
        )
        candidate, direct = arms["leased_spatial_moment_tree"], arms["cadence_1_spatial_moment_tree"]
        routed, exact, wrong = (
            arms["leased_routed_individual_tracker"], arms["leased_exact_tree_topk"],
            arms["leased_wrong_coordinate_moment_tree"],
        )
        total = lambda row: row["work"]["tx_frame_bytes"] + row["work"]["rx_frame_bytes"]
        reference_gain = _relative_gain(reference["mean_loss"], candidate["mean_loss"])
        direct_gain = _relative_gain(reference["mean_loss"], direct["mean_loss"])
        exact_dominance += int(exact["mean_loss"] <= candidate["mean_loss"] and total(exact) <= total(candidate))
        comparisons.append({
            **dict(zip(keys, key, strict=True)), "reference_arm": reference["arm"],
            "reference_loss": reference["mean_loss"], "candidate_loss": candidate["mean_loss"],
            "task_gain": reference_gain,
            "cadence_1_opportunity_positive": direct_gain > 0.0,
            "cadence_1_gain_retained": (
                reference_gain / direct_gain if direct_gain > 0.0 else -1.0
            ),
            "frame_reduction_vs_cadence_1": 1.0 - total(candidate) / max(total(direct), 1),
            "frame_reduction_vs_same_cadence_routed": 1.0 - total(candidate) / max(total(routed), 1),
            "gain_over_wrong_coordinates": _relative_gain(wrong["mean_loss"], candidate["mean_loss"]),
            "exact_tree_topk_loss": exact["mean_loss"], "candidate_frame_bytes": total(candidate),
            "exact_tree_topk_frame_bytes": total(exact),
        })
    primary = [row for row in comparisons if row["transport_profile"] == gate["primary_profile"]]
    seed_rows = []
    metric_names = (
        "task_gain", "cadence_1_gain_retained", "frame_reduction_vs_cadence_1",
        "frame_reduction_vs_same_cadence_routed", "gain_over_wrong_coordinates",
    )
    for seed in config["validation"]["event_seeds"]:
        rows = [row for row in primary if row["event_seed"] == seed]
        if len(rows) != gate["effective_cells_per_seed"]:
            raise ValueError("lease validation seed lacks an effective cell")
        means = {name: float(np.mean([row[name] for row in rows])) for name in metric_names}
        passes = sum(
            row["cadence_1_opportunity_positive"]
            and row["task_gain"] >= gate["minimum_task_gain_vs_whole_static_reference"]
            and row["cadence_1_gain_retained"] >= gate["minimum_cadence_1_gain_retained"]
            and row["frame_reduction_vs_cadence_1"]
            >= gate["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
            and row["gain_over_wrong_coordinates"] >= gate["minimum_gain_over_wrong_coordinates"]
            for row in rows
        )
        passed = (
            passes >= gate["minimum_passing_effective_cells_per_seed"]
            and means["task_gain"] >= gate["minimum_task_gain_vs_whole_static_reference"]
            and means["cadence_1_gain_retained"] >= gate["minimum_cadence_1_gain_retained"]
            and means["frame_reduction_vs_cadence_1"]
            >= gate["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
            and means["gain_over_wrong_coordinates"] >= gate["minimum_gain_over_wrong_coordinates"]
        )
        seed_rows.append({"event_seed": seed, **means, "passing_cells": passes, "passed": passed})
    aggregate = {name: float(np.mean([row[name] for row in seed_rows])) for name in metric_names}
    passing = sum(row["passed"] for row in seed_rows)
    passed = (
        passing >= gate["minimum_passing_validation_seeds"]
        and aggregate["task_gain"] >= gate["minimum_task_gain_vs_whole_static_reference"]
        and aggregate["cadence_1_gain_retained"] >= gate["minimum_cadence_1_gain_retained"]
        and aggregate["frame_reduction_vs_cadence_1"]
        >= gate["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
        and aggregate["gain_over_wrong_coordinates"] >= gate["minimum_gain_over_wrong_coordinates"]
    )
    decision = "GO_PERSISTENT_REPORTER_LEASE" if passed else "REJECT_FIXED_CADENCE_RESEARCH_EVENT_TRIGGERED_WAKE"
    return {
        "decision": decision, "comparison_rows": comparisons, "primary_seed_rows": seed_rows,
        "primary_means": aggregate, "passing_validation_seeds": passing,
        "exact_topk_dominance_cells_all_profiles": exact_dominance,
        "total_comparison_cells": len(comparisons), "stress_profile_is_rework_diagnostic": True,
    }


def run_reporter_lease_pilot(
    source: PreparedSpatialSource, config: Mapping[str, Any],
    base: Mapping[str, Any], parent: Mapping[str, Any],
) -> dict[str, Any]:
    config, base = validate_reporter_lease_config(config), validate_finite_hop_config(base)
    _validate_source(source)
    fit = fit_reporter_cadence(source, config, base, parent)
    selected = fit["selected_cadence"]
    if selected is None:
        return {"schema": config["schema"], "task_id": config["task_id"],
                "fit": fit, "cases": [], "gate": {"decision": "REJECT_FIXED_CADENCE_BEFORE_VALIDATION"},
                "test_partition_used": False, "boundaries": dict(config["boundaries"])}
    event = parent["event_process"]
    fit_plans = tuple(generate_event_plan(
        source.coords_xy, len(source.native_background), source.sigma_m,
        float(base["pilot_matrix"]["amplitude_sigma"]), event, seed=int(seed),
    ) for seed in config["cadence_fit"]["event_seeds"])
    plans = tuple(generate_event_plan(
        source.coords_xy, len(source.native_background), source.sigma_m,
        float(base["pilot_matrix"]["amplitude_sigma"]), event, seed=int(seed),
    ) for seed in config["validation"]["event_seeds"])
    cases, graph_rows = [], []
    for cell in config["effective_cells"]:
        roster, coords, k, tree, static, sentinels = _cell_assets(
            source, base, parent, cell, fit_plans
        )
        graph_rows.append({"density": cell["density"], "budget_id": cell["budget_id"],
                           "nodes": len(roster), "budget_k": k, "maximum_tree_hops": tree.maximum_depth,
                           "coordinate_sha256": tree.coordinate_sha256,
                           "radio_graph_sha256": tree.radio_graph_sha256,
                           "data_tree_sha256": tree.data_tree_sha256})
        wrong = np.random.default_rng(int(event["wrong_coordinate_seed"]) + len(roster)).permutation(len(roster))
        static_actions = tuple(static for _ in range(len(source.native_background) - 1))
        round_actions = tuple(tuple(
            (step * k + offset) % len(roster) for offset in range(k)
        ) for step in range(len(source.native_background) - 1))
        for plan in plans:
            codes = one_byte_scores(
                source.native_background[:, roster] + plan.signal[:, roster],
                source.availability[:, roster],
            )
            ideal = _ideal_tracker_actions(
                codes, coords, k, static, int(base["score_codec"]["trigger_code"])
            )
            for profile in config["validation"]["transport_profiles"]:
                identity = {"density": cell["density"], "budget_id": cell["budget_id"],
                            "budget_k": k, "event_seed": plan.seed, "transport_profile": profile,
                            "selected_cadence": selected, "source_id": "freiburg_weather",
                            "roster_nodes": len(roster), "amplitude_sigma": plan.amplitude_sigma,
                            "background": "native_validation",
                            "static_source_node_ids": [
                                source.node_ids[int(roster[node])] for node in static
                            ],
                            "sentinel_source_node_ids": [
                                source.node_ids[int(roster[node])] for node in sentinels
                            ]}
                for arm, actions in (("static_fit", static_actions), ("round_robin", round_actions),
                                     ("ideal_coordinator_tracker", ideal)):
                    row = _evaluate(arm, actions, actions, plan, source, roster, k)
                    privileged = arm == "ideal_coordinator_tracker"
                    row.update({**identity, "admission_eligible": not privileged, "privileged": privileged,
                                "work": None if privileged else {"low_rate_sensing_attempts": len(actions) * len(roster),
                                                                  **_zero_work(len(roster))["totals"]},
                                "rich_sensing_requests": len(actions) * k,
                                "rich_sensing_realized": len(actions) * k, "assignment_failures": 0})
                    cases.append(row)
                for arm in LEASE_ARMS[3:]:
                    cadence = 1 if arm == "cadence_1_spatial_moment_tree" else selected
                    result = _protocol(
                        arm, codes, tree, coords, k=k, static=static, sentinels=sentinels,
                        cadence=cadence, base=base, profile=profile,
                        seed=int(plan.seed) + int(base["transport"]["transport_seed_offset"]), wrong=wrong,
                    )
                    row = _evaluate(arm, result.requested_actions, result.realized_actions,
                                    plan, source, roster, k)
                    _attach_protocol(row, result, len(roster)), row.update(identity)
                    cases.append(row)
    return {"schema": config["schema"], "task_id": config["task_id"],
            "development_only": True, "consumed_validation_replay": True,
            "test_partition_used": False, "fit": fit, "selected_cadence": selected,
            "source_calibration": source.calibration, "graph_layers": graph_rows, "cases": cases,
            "gate": _validation_gate(cases, config), "boundaries": dict(config["boundaries"])}


__all__ = ["LEASE_ARMS", "fit_reporter_cadence", "run_reporter_lease_pilot",
           "validate_reporter_lease_config"]

"""Evaluation and decision logic for the paid finite-hop spatial-event pilot."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_network import build_geometry_tree
from autorole.data.spatial_event_protocols import ProtocolResult, one_byte_scores, run_protocol
from autorole.data.spatial_event_task import (
    PreparedSpatialSource,
    SpatialEventPlan,
    density_rosters,
    generate_event_plan,
)


DYNAMIC_ARMS = (
    "fixed_sentinel_tracker", "routed_individual_topk", "routed_individual_tracker",
    "exact_tree_topk", "spatial_moment_tree", "wrong_coordinate_moment_tree",
)
ALL_ARMS = ("static_fit", "round_robin") + DYNAMIC_ARMS + ("ideal_coordinator_tracker",)


def validate_finite_hop_config(config: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(config)
    required = (
        "parent_task", "pilot_matrix", "graph_layers", "transport", "information_cut",
        "score_codec", "arms", "work", "metric", "gate", "boundaries",
    )
    if (
        value.get("schema") != "autorole.spatial-event-finite-hop-pilot.v1"
        or value.get("task_id") != "native-freiburg-moving-gaussian-paid-finite-hop-v1"
        or any(not isinstance(value.get(name), Mapping) for name in required)
    ):
        raise ValueError("finite-hop pilot schema, task, or section roster changed")
    parent = value["parent_task"]
    if (
        parent.get("path") != "configs/tasks/spatial_event_opportunity_pilot.yaml"
        or parent.get("source") != "freiburg_weather" or parent.get("channel") != "Ta_deg_C"
        or parent.get("evaluation_split") != "validation_only_already_consumed"
        or parent.get("test_partition_used") is not False
        or len(str(parent.get("sha256", ""))) != 64
    ):
        raise ValueError("finite-hop parent task identity changed")
    matrix = value["pilot_matrix"]
    if (
        tuple(matrix.get("densities", ())) != ("native_full", "geometry_farthest_half")
        or tuple(matrix.get("budgets", ())) != ("fixed_k_4", "fixed_fraction_20pct")
        or float(matrix.get("amplitude_sigma", 0.0)) != 4.0
        or matrix.get("background") != "native_validation"
        or tuple(int(seed) for seed in matrix.get("event_seeds", ()))
        != (202609223, 202609233, 202609241, 202609251, 202609263)
        or tuple(matrix.get("transport_profiles", ())) != ("no_loss", "synthetic_stress")
        or int(matrix.get("maximum_cases", 0)) != 40
    ):
        raise ValueError("finite-hop bounded pilot matrix changed")
    graph = value["graph_layers"]
    if (
        int(graph.get("neighbors", 0)) != 5 or int(graph.get("maximum_tree_hops", 0)) != 3
        or graph.get("graph_fit_uses_task_outcomes") is not False
        or "not_measured" not in str(graph.get("radio_semantics"))
    ):
        raise ValueError("finite-hop graph boundary changed")
    transport = value["transport"]
    integer_fields = {
        "transport_seed_offset": 800000, "bitrate_bps": 250000,
        "data_frame_overhead_bytes": 9, "ack_bytes": 5, "propagation_delay_us": 1,
        "ack_turnaround_us": 192, "retry_backoff_us": 320, "max_retries": 2,
        "scheduled_receive_window_us": 2000, "deadline_us": 300000,
    }
    if (
        transport.get("model") != "deterministic_keyed_frame_erasure_analytic_no_contention"
        or any(int(transport.get(name, -1)) != expected for name, expected in integer_fields.items())
        or set(transport.get("profiles", {})) != {"no_loss", "synthetic_stress"}
        or transport.get("boundaries", {}).get("distances_affect_graph_only_not_loss_or_timing")
        is not True
    ):
        raise ValueError("finite-hop transport model changed")
    for profile in transport["profiles"].values():
        probabilities = tuple(float(profile[name]) for name in (
            "good_drop_probability", "bad_drop_probability", "good_to_bad_probability",
            "bad_to_good_probability",
        ))
        if any(not 0.0 <= probability <= 1.0 for probability in probabilities):
            raise ValueError("finite-hop loss probability is outside [0,1]")
    codec = value["score_codec"]
    if (
        int(codec.get("local_payload_bytes", 0)) != 1
        or int(codec.get("unavailable_code", -1)) != 255
        or int(codec.get("trigger_code", -1)) != 51
        or int(codec.get("moment_summary_bytes", 0)) != 9
        or int(codec.get("exact_topk_entry_bytes", 0)) != 2
    ):
        raise ValueError("finite-hop score codec changed")
    gate = value["gate"]
    expected_gate = {
        "minimum_task_gain_vs_whole_static_reference": 0.10,
        "minimum_ideal_tracker_gain_retained": 0.80,
        "minimum_tx_plus_rx_frame_byte_reduction_vs_routed_individual_tracker": 0.25,
        "minimum_gain_over_wrong_coordinates": 0.05,
    }
    if (
        gate.get("primary_profile") != "no_loss"
        or int(gate.get("minimum_passing_validation_seeds", 0)) != 4
        or int(gate.get("validation_seed_count", 0)) != 5
        or int(gate.get("minimum_passing_cells_per_seed", 0)) != 3
        or int(gate.get("cells_per_seed", 0)) != 4
        or any(float(gate.get(name, -1.0)) != expected for name, expected in expected_gate.items())
        or gate.get("require_exact_denominators") is not True
        or gate.get("require_both_budgets_and_densities") is not True
    ):
        raise ValueError("finite-hop gate changed")
    boundaries = value["boundaries"]
    if (
        boundaries.get("development_only") is not True
        or boundaries.get("consumed_validation_replay") is not True
        or boundaries.get("synthetic_event_truth") is not True
        or any(boundaries.get(name) is not False for name in (
            "native_event_claim", "measured_radio_or_energy", "role_necessity_claim",
            "learner_or_simulator_used", "firmware_or_hardware_used",
        ))
        or value.get("output_json")
        != "outputs/p1r_spatial/spatial_event_finite_hop_pilot_v1.json"
    ):
        raise ValueError("finite-hop evidence boundary or output changed")
    return value


def _budget_k(parent: Mapping[str, Any], budget_id: str, nodes: int) -> int:
    row = next(item for item in parent["budgets"] if item["id"] == budget_id)
    count = int(row["value"]) if row["kind"] == "fixed_k" else int(round(nodes * row["value"]))
    if not 1 <= count < nodes:
        raise ValueError("finite-hop budget does not select a strict subset")
    return count


def _fit_static(
    fit_plans: tuple[SpatialEventPlan, ...], roster: np.ndarray,
    availability: np.ndarray, k: int,
) -> tuple[int, ...]:
    mass = sum(np.abs(plan.signal[plan.active][:, roster]).sum(axis=0) for plan in fit_plans)
    mass *= availability[roster]
    return tuple(int(node) for node in np.argsort(-mass, kind="stable")[:k])


def _fit_sentinels(
    fit_plans: tuple[SpatialEventPlan, ...], roster: np.ndarray,
    availability: np.ndarray, count: int,
) -> tuple[int, ...]:
    matrix = np.concatenate([np.abs(plan.signal[plan.active][:, roster]) for plan in fit_plans])
    matrix *= availability[roster][None, :]
    selected: list[int] = []
    covered = np.zeros(len(matrix), dtype=np.float64)
    for _ in range(count):
        gains = np.asarray([
            -np.inf if node in selected else np.maximum(covered, matrix[:, node]).sum()
            for node in range(len(roster))
        ])
        chosen = int(np.argmax(gains))
        selected.append(chosen)
        covered = np.maximum(covered, matrix[:, chosen])
    return tuple(selected)


def _ideal_tracker_actions(
    codes: np.ndarray, coords: np.ndarray, k: int, static: tuple[int, ...], trigger: int,
) -> tuple[tuple[int, ...], ...]:
    previous: np.ndarray | None = None
    velocity = np.zeros(2, dtype=np.float64)
    rows = []
    for row in codes[:-1]:
        valid = np.flatnonzero((row != 255) & (row > trigger))
        if len(valid):
            weights = row[valid].astype(np.float64) - trigger
            center = np.average(coords[valid], axis=0, weights=weights)
            if previous is not None:
                velocity = center - previous
            prediction, previous = center + velocity, center
            chosen = np.argsort(np.linalg.norm(coords - prediction, axis=1), kind="stable")[:k]
            rows.append(tuple(int(node) for node in chosen))
        else:
            rows.append(static)
    return tuple(rows)


def _selection_sha(requested: tuple[tuple[int, ...], ...], realized: tuple[tuple[int, ...], ...]) -> str:
    raw = repr((requested, realized)).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def _evaluate(
    arm: str, requested: tuple[tuple[int, ...], ...], realized: tuple[tuple[int, ...], ...],
    plan: SpatialEventPlan, source: PreparedSpatialSource, roster: np.ndarray, k: int,
) -> dict[str, Any]:
    if len(requested) != len(plan.signal) - 1 or len(realized) != len(requested):
        raise ValueError("finite-hop action roster does not span every causal source step")
    losses, hits, distances, shortfalls, changes = [], [], [], [], []
    prior: tuple[int, ...] | None = None
    for row_index, target in enumerate(range(1, len(plan.signal))):
        if not plan.active[target]:
            continue
        local_available = source.availability[target, roster]
        truth = np.abs(plan.signal[target, roster])
        oracle = float(np.sort(truth[local_available])[-min(k, int(local_available.sum())):].sum())
        action = tuple(int(node) for node in realized[row_index])
        if len(set(action)) != len(action) or any(not 0 <= node < len(roster) for node in action):
            raise ValueError("finite-hop realized action contains an invalid local node")
        available_action = [node for node in action if local_available[node]]
        captured = float(truth[available_action].sum())
        losses.append(float(np.clip(1.0 - captured / max(oracle, 1e-12), 0.0, 1.0)))
        region = np.flatnonzero(
            np.linalg.norm(source.coords_xy[roster] - plan.centers_xy[target], axis=1) <= plan.sigma_m
        )
        hits.append(float(any(node in set(region.tolist()) for node in available_action)))
        fallback_distance = float(
            np.linalg.norm(np.ptp(source.coords_xy[roster], axis=0)) / plan.sigma_m
        )
        distances.append(float(np.min(np.linalg.norm(
            source.coords_xy[roster[np.asarray(available_action, dtype=np.int64)]]
            - plan.centers_xy[target], axis=1
        )) / plan.sigma_m) if available_action else fallback_distance)
        shortfalls.append(float((k - len(action)) / k))
        if prior is not None:
            changes.append(1.0 - len(set(prior) & set(action)) / max(k, 1))
        prior = action
    if not losses:
        raise ValueError("finite-hop task has no active target denominator")
    entries = k + sum(len(set(now) - set(before)) for before, now in zip(requested[:-1], requested[1:], strict=True))
    return {
        "arm": arm, "mean_loss": float(np.mean(losses)), "active_target_steps": len(losses),
        "region_hit_rate": float(np.mean(hits)),
        "nearest_reporter_distance_over_sigma": float(np.mean(distances)),
        "rich_reporter_shortfall_rate": float(np.mean(shortfalls)),
        "action_change_rate": float(np.mean(changes)) if changes else 0.0,
        "mean_requested_reporter_dwell_steps": float(len(requested) * k / max(entries, 1)),
        "action_sha256": _selection_sha(requested, realized),
    }


def _zero_work(node_count: int) -> dict[str, object]:
    names = (
        "origin_payload_bytes", "relay_payload_byte_hops", "data_frame_bytes",
        "ack_frame_bytes", "tx_frame_bytes", "rx_frame_bytes", "tx_airtime_us",
        "rx_airtime_us", "scheduled_receive_window_us", "attempts", "retries",
        "failed_one_hop_frames",
    )
    return {"totals": {name: 0 for name in names}, "maximum_per_node": {name: 0 for name in names},
            "per_node_sha256": hashlib.sha256(np.zeros((len(names), node_count), dtype="<i8").tobytes()).hexdigest()}


def _attach_protocol(row: dict[str, Any], result: ProtocolResult, nodes: int) -> None:
    row.update({
        "admission_eligible": True, "privileged": False,
        "work": {"low_rate_sensing_attempts": (len(result.requested_actions)) * nodes,
                 **result.work["totals"]},
        "maximum_per_node_transport_work": result.work["maximum_per_node"],
        "per_node_transport_work_sha256": result.work["per_node_sha256"],
        "uplink_transport_work": result.uplink_work["totals"],
        "assignment_transport_work": result.assignment_work["totals"],
        "rich_sensing_requests": result.rich_sensing_requests,
        "rich_sensing_realized": result.rich_sensing_realized,
        "assignment_failures": result.assignment_failures,
        "integer_adds": result.integer_adds, "integer_multiplies": result.integer_multiplies,
        "integer_compares": result.integer_compares,
        "p95_uplink_latency_us": float(np.percentile(result.uplink_latencies_us, 95)),
        "p95_assignment_latency_us": float(np.percentile(result.assignment_latencies_us, 95)),
    })


def _relative_gain(reference: float, candidate: float) -> float:
    return (reference - candidate) / max(reference, 1e-12)


def _gate(cases: list[dict[str, Any]], gate: Mapping[str, Any]) -> dict[str, Any]:
    fields = ("density", "budget_id", "transport_profile", "event_seed")
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in cases:
        grouped.setdefault(tuple(row[name] for name in fields), {})[row["arm"]] = row
    comparisons = []
    for key, arms in sorted(grouped.items()):
        if set(arms) != set(ALL_ARMS):
            raise ValueError("finite-hop case lacks one or more frozen arms")
        reference_name = min(("static_fit", "round_robin"), key=lambda name: (arms[name]["mean_loss"], name))
        reference, candidate = arms[reference_name], arms["spatial_moment_tree"]
        ideal, routed, wrong = (
            arms["ideal_coordinator_tracker"], arms["routed_individual_tracker"],
            arms["wrong_coordinate_moment_tree"],
        )
        candidate_bytes = candidate["work"]["tx_frame_bytes"] + candidate["work"]["rx_frame_bytes"]
        routed_bytes = routed["work"]["tx_frame_bytes"] + routed["work"]["rx_frame_bytes"]
        if len({int(row["active_target_steps"]) for row in arms.values()}) != 1:
            raise ValueError("finite-hop arm denominators differ within one paired case")
        task_gain = _relative_gain(reference["mean_loss"], candidate["mean_loss"])
        ideal_gain = _relative_gain(reference["mean_loss"], ideal["mean_loss"])
        comparisons.append({
            **dict(zip(fields, key, strict=True)), "reference_arm": reference_name,
            "reference_loss": reference["mean_loss"], "candidate_loss": candidate["mean_loss"],
            "task_gain": task_gain,
            # A non-positive ideal opportunity is a scientific failure, not a
            # missing row that may be silently dropped from a mean.
            "ideal_tracker_gain_retained": task_gain / ideal_gain if ideal_gain > 0.0 else -1.0,
            "ideal_tracker_opportunity_positive": ideal_gain > 0.0,
            "frame_byte_reduction_vs_routed_individual_tracker": 1.0 - candidate_bytes / max(routed_bytes, 1),
            "gain_over_wrong_coordinates": _relative_gain(wrong["mean_loss"], candidate["mean_loss"]),
            "exact_tree_topk_loss": arms["exact_tree_topk"]["mean_loss"],
            "routed_individual_topk_loss": arms["routed_individual_topk"]["mean_loss"],
            "active_target_steps": candidate["active_target_steps"],
        })
    primary = [row for row in comparisons if row["transport_profile"] == gate["primary_profile"]]
    seed_rows = []
    for seed in sorted({row["event_seed"] for row in primary}):
        rows = [row for row in primary if row["event_seed"] == seed]
        if len(rows) != int(gate["cells_per_seed"]):
            raise ValueError("primary seed lacks both densities and budgets")
        aggregate = {
            name: float(np.mean([row[name] for row in rows]))
            for name in ("task_gain", "ideal_tracker_gain_retained",
                         "frame_byte_reduction_vs_routed_individual_tracker",
                         "gain_over_wrong_coordinates")
        }
        cell_passes = sum(
            row["task_gain"] >= gate["minimum_task_gain_vs_whole_static_reference"]
            and row["ideal_tracker_gain_retained"] >= gate["minimum_ideal_tracker_gain_retained"]
            and row["frame_byte_reduction_vs_routed_individual_tracker"]
            >= gate["minimum_tx_plus_rx_frame_byte_reduction_vs_routed_individual_tracker"]
            and row["gain_over_wrong_coordinates"] >= gate["minimum_gain_over_wrong_coordinates"]
            for row in rows
        )
        passed = (
            cell_passes >= int(gate["minimum_passing_cells_per_seed"])
            and aggregate["task_gain"] >= gate["minimum_task_gain_vs_whole_static_reference"]
            and aggregate["ideal_tracker_gain_retained"] >= gate["minimum_ideal_tracker_gain_retained"]
            and aggregate["frame_byte_reduction_vs_routed_individual_tracker"]
            >= gate["minimum_tx_plus_rx_frame_byte_reduction_vs_routed_individual_tracker"]
            and aggregate["gain_over_wrong_coordinates"] >= gate["minimum_gain_over_wrong_coordinates"]
        )
        seed_rows.append({"event_seed": seed, **aggregate, "passing_cells": cell_passes,
                          "required_passing_cells": int(gate["minimum_passing_cells_per_seed"]),
                          "passed": passed})
    means = {name: float(np.mean([row[name] for row in seed_rows])) for name in (
        "task_gain", "ideal_tracker_gain_retained",
        "frame_byte_reduction_vs_routed_individual_tracker", "gain_over_wrong_coordinates",
    )}
    passing = sum(row["passed"] for row in seed_rows)
    decision = (
        "GO_PAID_SPATIAL_MOMENT_SUMMARY"
        if passing >= gate["minimum_passing_validation_seeds"] and
        means["task_gain"] >= gate["minimum_task_gain_vs_whole_static_reference"] and
        means["ideal_tracker_gain_retained"] >= gate["minimum_ideal_tracker_gain_retained"] and
        means["frame_byte_reduction_vs_routed_individual_tracker"]
        >= gate["minimum_tx_plus_rx_frame_byte_reduction_vs_routed_individual_tracker"] and
        means["gain_over_wrong_coordinates"] >= gate["minimum_gain_over_wrong_coordinates"]
        else "REWORK_OR_REJECT_SPATIAL_MOMENT_SUMMARY"
    )
    return {"decision": decision, "case_count": len(comparisons), "comparison_rows": comparisons,
            "primary_seed_rows": seed_rows, "primary_means": means,
            "passing_validation_seeds": passing, "required_passing_validation_seeds": 4,
            "stress_profile_is_rework_diagnostic": True}


def run_finite_hop_pilot(
    source: PreparedSpatialSource, config: Mapping[str, Any], parent: Mapping[str, Any]
) -> dict[str, Any]:
    config = validate_finite_hop_config(config)
    if source.source_id != "freiburg_weather" or source.channel != "Ta_deg_C":
        raise ValueError("finite-hop pilot requires the train-calibrated Freiburg source")
    event = parent["event_process"]
    fit_plans = tuple(generate_event_plan(
        source.coords_xy, len(source.native_background), source.sigma_m,
        float(config["pilot_matrix"]["amplitude_sigma"]), event, seed=int(seed),
    ) for seed in event["fit_seeds"])
    validation = tuple(generate_event_plan(
        source.coords_xy, len(source.native_background), source.sigma_m,
        float(config["pilot_matrix"]["amplitude_sigma"]), event, seed=int(seed),
    ) for seed in config["pilot_matrix"]["event_seeds"])
    rows, graph_rows = [], []
    for density, roster_tuple in density_rosters(source.coords_xy).items():
        roster = np.asarray(roster_tuple, dtype=np.int64)
        coords = source.coords_xy[roster]
        tree = build_geometry_tree(
            coords, neighbors=int(config["graph_layers"]["neighbors"]),
            maximum_hops=int(config["graph_layers"]["maximum_tree_hops"]),
        )
        graph_rows.append({
            "density": density, "nodes": len(roster), "root_local_node": tree.root,
            "root_source_node_id": source.node_ids[int(roster[tree.root])],
            "maximum_tree_hops": tree.maximum_depth,
            "undirected_radio_proxy_edges": sum(len(row) for row in tree.neighbors) // 2,
            "coordinate_sha256": tree.coordinate_sha256,
            "radio_graph_sha256": tree.radio_graph_sha256,
            "data_tree_sha256": tree.data_tree_sha256,
            "roster_source_node_ids": [source.node_ids[int(node)] for node in roster],
        })
        wrong_rng = np.random.default_rng(int(event["wrong_coordinate_seed"]) + len(roster))
        wrong_permutation = wrong_rng.permutation(len(roster))
        local_fit = tuple(SpatialEventPlan(
            signal=plan.signal, active=plan.active, centers_xy=plan.centers_xy,
            event_ids=plan.event_ids, quadrants=plan.quadrants, sigma_m=plan.sigma_m,
            amplitude_sigma=plan.amplitude_sigma, seed=plan.seed,
        ) for plan in fit_plans)
        for budget_id in config["pilot_matrix"]["budgets"]:
            k = _budget_k(parent, budget_id, len(roster))
            static = _fit_static(local_fit, roster, source.train_pair_availability_rate, k)
            sentinel_count = max(1, int(np.ceil(0.15 * len(roster))))
            sentinels = _fit_sentinels(
                local_fit, roster, source.train_pair_availability_rate, sentinel_count
            )
            for plan in validation:
                observations = source.native_background[:, roster] + plan.signal[:, roster]
                codes = one_byte_scores(observations, source.availability[:, roster])
                static_actions = tuple(static for _ in range(len(codes) - 1))
                round_actions = tuple(tuple(
                    (step * k + offset) % len(roster) for offset in range(k)
                ) for step in range(len(codes) - 1))
                ideal_actions = _ideal_tracker_actions(
                    codes, coords, k, static, int(config["score_codec"]["trigger_code"])
                )
                for profile_name in config["pilot_matrix"]["transport_profiles"]:
                    identity = {
                        "source_id": "freiburg_weather", "density": density,
                        "roster_nodes": len(roster), "budget_id": budget_id, "budget_k": k,
                        "amplitude_sigma": plan.amplitude_sigma, "background": "native_validation",
                        "event_seed": plan.seed, "transport_profile": profile_name,
                        "static_source_node_ids": [source.node_ids[int(roster[node])] for node in static],
                        "sentinel_source_node_ids": [source.node_ids[int(roster[node])] for node in sentinels],
                    }
                    for arm, actions in (
                        ("static_fit", static_actions), ("round_robin", round_actions),
                        ("ideal_coordinator_tracker", ideal_actions),
                    ):
                        row = _evaluate(arm, actions, actions, plan, source, roster, k)
                        privileged = arm == "ideal_coordinator_tracker"
                        row.update({**identity, "admission_eligible": not privileged,
                                    "privileged": privileged, "work": None if privileged else {
                                        "low_rate_sensing_attempts": (len(codes) - 1) * len(roster),
                                        **_zero_work(len(roster))["totals"]},
                                    "rich_sensing_requests": (len(codes) - 1) * k,
                                    "rich_sensing_realized": (len(codes) - 1) * k,
                                    "assignment_failures": 0})
                        rows.append(row)
                    for arm in DYNAMIC_ARMS:
                        result = run_protocol(
                            arm, codes, tree, coords, k=k, static=static, sentinels=sentinels,
                            trigger_code=int(config["score_codec"]["trigger_code"]),
                            transport_config=config["transport"],
                            loss_config=config["transport"]["profiles"][profile_name],
                            seed=int(plan.seed) + int(config["transport"]["transport_seed_offset"]),
                            wrong_coordinate_permutation=wrong_permutation,
                        )
                        row = _evaluate(
                            arm, result.requested_actions, result.realized_actions,
                            plan, source, roster, k,
                        )
                        _attach_protocol(row, result, len(roster))
                        row.update(identity)
                        rows.append(row)
    return {
        "schema": config["schema"], "task_id": config["task_id"],
        "development_only": True, "consumed_validation_replay": True,
        "test_partition_used": False, "graph_layers": graph_rows,
        "source_calibration": source.calibration, "cases": rows,
        "gate": _gate(rows, config["gate"]), "boundaries": dict(config["boundaries"]),
    }


__all__ = ["ALL_ARMS", "DYNAMIC_ARMS", "run_finite_hop_pilot", "validate_finite_hop_config"]

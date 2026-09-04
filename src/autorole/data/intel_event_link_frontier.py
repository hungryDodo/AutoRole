"""Bounded Intel event-allocation matrix under aggregate directed PRR sensitivity."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from autorole.data.intel_directed_link import (
    DirectedDataTree,
    SelectedPrrMatrix,
    parse_selected_prr_matrix,
)
from autorole.data.intel_event_attribution import (
    ActionTrace,
    build_action_trace,
    common_mask_comparison,
)
from autorole.data.intel_event_link_config import EXPECTED_NODE_ROSTER, RANGE_KEYS
from autorole.data.intel_event_link_mechanisms import (
    LinkMechanism,
    LinkMechanismRun,
    choose_etx_tree,
    event_mechanisms,
    reference_mechanisms,
    run_link_mechanism,
)
from autorole.data.intel_event_mechanisms import fit_trigger_calibration
from autorole.data.intel_event_model import fit_intel_event_model, greedy_covariance_nodes
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


def _indices(timestamps: np.ndarray, bounds: Sequence[str]) -> np.ndarray:
    start, stop = (np.datetime64(value, "ns") for value in bounds)
    result = np.flatnonzero((timestamps >= start) & (timestamps < stop))
    if len(result) < 3 or np.any(result[1:] != result[:-1] + 1):
        raise ValueError("Intel aggregate-link interval is not contiguous")
    return result


def _gain(candidate: float, reference: float) -> float:
    if reference <= 0 or not all(map(math.isfinite, (candidate, reference))):
        raise ValueError("Intel aggregate-link gain is invalid")
    return 1.0 - candidate / reference


def _paired_interval(
    candidate: Mapping[str, object], reference: Mapping[str, object]
) -> list[float]:
    left, right = candidate["blocks"], reference["blocks"]
    if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right):
        raise ValueError("Intel aggregate-link block roster changed")
    generator = np.random.default_rng(2026090402)
    rosters = generator.integers(0, len(left), size=(4000, len(left)))
    gains = []
    for roster in rosters:
        candidate_mse = sum(left[index]["sse"] for index in roster) / sum(
            left[index]["n"] for index in roster
        )
        reference_mse = sum(right[index]["sse"] for index in roster) / sum(
            right[index]["n"] for index in roster
        )
        gains.append(_gain(candidate_mse, reference_mse))
    return list(map(float, np.quantile(gains, (0.025, 0.975))))


def _tree_id(tree: DirectedDataTree) -> str:
    return f"h{tree.max_hops}_root{tree.root}"


def _tree_document(tree: DirectedDataTree) -> dict[str, object]:
    paths = []
    for path in tree.paths:
        hops = []
        for source, destination in zip(path.nodes, path.nodes[1:]):
            forward = tree.matrix.probability(source, destination)
            reverse = tree.matrix.probability(destination, source)
            hops.append({
                "source": source,
                "destination": destination,
                "forward_prr": forward,
                "reverse_ack_prr": reverse,
                "bidirectional_etx": 1.0 / (float(forward) * float(reverse)),
            })
        paths.append({
            "source": path.source,
            "nodes": list(path.nodes),
            "hops": hops,
            "path_hops": path.hops,
            "bidirectional_etx": path.bidirectional_etx,
            "end_to_end_data_probability": path.end_to_end_data_probability,
            "end_to_end_ack_probability": path.end_to_end_ack_probability,
        })
    document: dict[str, object] = {
        "id": _tree_id(tree),
        "root": tree.root,
        "maximum_allowed_hops": tree.max_hops,
        "realized_maximum_hops": tree.maximum_hops,
        "minimum_directed_prr": tree.min_prr,
        "parent_edges": [list(edge) for edge in tree.parent_edges],
        "total_bidirectional_etx": sum(path.bidirectional_etx for path in tree.paths),
        "worst_bidirectional_etx": max(path.bidirectional_etx for path in tree.paths),
        "paths": paths,
    }
    raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    document["tree_sha256"] = hashlib.sha256(raw).hexdigest()
    return document


def _etx_penalty(tree: DirectedDataTree, node_ids: Sequence[str]) -> np.ndarray:
    nonroot = [
        tree.path_for(node).bidirectional_etx for node in node_ids if node != tree.root
    ]
    median = float(np.median(nonroot))
    if median <= 0 or not math.isfinite(median):
        raise ValueError("Intel aggregate-link ETX penalty is invalid")
    return np.asarray([
        1.0 if node == tree.root else max(1.0, tree.path_for(node).bidirectional_etx / median)
        for node in node_ids
    ], dtype=np.float64)


def _build_traces(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: np.ndarray,
    model,
    calibration,
    static_nodes: tuple[int, ...],
    diagonal_static_nodes: tuple[int, ...],
    tree: DirectedDataTree,
    config: Mapping[str, object],
) -> dict[str, ActionTrace]:
    traces = {}
    budget = 4
    for selector in config["matrix"]["reference_selectors"]:
        traces[selector] = build_action_trace(
            normalized,
            observed,
            indices,
            model,
            calibration,
            diagonal_static_nodes if selector == "static_diagonal_information_k4" else static_nodes,
            selector,
            budget_count=budget,
        )
    traces["event_r20"] = build_action_trace(
        normalized, observed, indices, model, calibration, static_nodes, "event_r20",
        budget_count=budget,
    )
    for age in config["matrix"]["heartbeat_max_ages"]:
        traces[f"event_r20_hb{age}"] = build_action_trace(
            normalized, observed, indices, model, calibration, static_nodes, "event_r20",
            budget_count=budget, heartbeat_max_age=int(age),
        )
    traces["event_r20_etx_penalty"] = build_action_trace(
        normalized, observed, indices, model, calibration, static_nodes, "event_r20",
        budget_count=budget, event_threshold_multipliers=_etx_penalty(tree, EXPECTED_NODE_ROSTER),
    )
    if set(traces) != set(config["matrix"]["reference_selectors"]) | set(
        config["matrix"]["event_trace_variants"]
    ):
        raise AssertionError("Intel aggregate-link trace roster changed")
    return traces


def _run_phase(
    values: np.ndarray,
    observed: np.ndarray,
    indices: np.ndarray,
    model,
    calibration,
    static_nodes: tuple[int, ...],
    diagonal_static_nodes: tuple[int, ...],
    fit_availability: np.ndarray,
    trees: Sequence[DirectedDataTree],
    config: Mapping[str, object],
    *,
    minutes: int,
    block_steps: int,
) -> dict[str, dict[str, LinkMechanismRun]]:
    normalized = model.normalize(values, observed)
    mechanisms = (*reference_mechanisms(), *event_mechanisms())
    expected = int(config["matrix"]["expected_rows_per_route_and_phase"])
    if len(mechanisms) != expected or len({row.id for row in mechanisms}) != expected:
        raise AssertionError("Intel aggregate-link mechanism roster changed")
    transport = config["transport"]
    rows = {}
    for tree in trees:
        traces = _build_traces(
            normalized, observed, indices, model, calibration, static_nodes,
            diagonal_static_nodes, tree, config,
        )
        rows[_tree_id(tree)] = {
            mechanism.id: run_link_mechanism(
                raw_values=values,
                observed=observed,
                model=model,
                calibration=calibration,
                source_trace=traces[mechanism.source_trace_id],
                source_trace_id=mechanism.source_trace_id,
                tree=tree,
                node_ids=EXPECTED_NODE_ROSTER,
                fit_availability=fit_availability,
                mechanism=mechanism,
                transport_seed=int(transport["transport_seed"]),
                outcome_namespace=f"intel_event_aggregate_link_v1__{minutes}min",
                payload_bytes=int(transport["measurement_payload_bytes"]),
                frame_overhead_bytes=int(transport["frame_overhead_bytes"]),
                ack_bytes=int(transport["ack_frame_bytes"]),
                bitrate_bps=int(transport["bitrate_bps"]),
                propagation_delay_us=int(transport["propagation_delay_us"]),
                ack_turnaround_us=int(transport["ack_turnaround_us"]),
                retry_backoff_us=int(transport["retry_backoff_us"]),
                deadline_us=int(transport["deadline_us"]),
                block_steps=block_steps,
            )
            for mechanism in mechanisms
        }
    return rows


def _axis(row: Mapping[str, object], name: str) -> float:
    network = row["network"]
    if name == "maximum_node_tx_bytes":
        return float(network["maximum_per_node"]["tx_bytes"])
    if name == "maximum_node_rx_bytes":
        return float(network["maximum_per_node"]["rx_bytes"])
    value = network[name]
    if value is None:
        return math.inf
    return float(value)


def _work_comparison(
    candidate: Mapping[str, object],
    reference: Mapping[str, object],
    config: Mapping[str, object],
) -> dict[str, object]:
    axes = {}
    for name in config["work"]["primary_nonincrease_axes"]:
        left, right = _axis(candidate, name), _axis(reference, name)
        axes[name] = {
            "candidate": left,
            "reference": right,
            "ratio": left / right if right else (1.0 if left == 0 else math.inf),
            "nonincrease": left <= right,
        }
    guards = {}
    for name in config["work"]["separate_guards"]:
        left, right = _axis(candidate, name), _axis(reference, name)
        guards[name] = {"candidate": left, "reference": right, "nonincrease": left <= right}
    return {
        "axes": axes,
        "guards": guards,
        "all_primary_axes_nonincrease": all(row["nonincrease"] for row in axes.values()),
        "all_failure_latency_guards_nonincrease": all(
            row["nonincrease"] for row in guards.values()
        ),
    }


def _select(
    validation: Mapping[str, Mapping[str, LinkMechanismRun]],
    config: Mapping[str, object],
) -> dict[str, object]:
    references = {row.id: row for row in reference_mechanisms() if row.admission_eligible}
    candidates = {row.id: row for row in event_mechanisms() if row.admission_eligible}
    best_by_route = {}
    for route, rows in validation.items():
        reference = min(
            references,
            key=lambda name: (float(rows[name].summary["full_mse"]), name),
        )
        best_by_route[route] = reference
    route = min(
        best_by_route,
        key=lambda name: (
            float(validation[name][best_by_route[name]].summary["full_mse"]), name
        ),
    )
    reference = best_by_route[route]
    feasible = [
        name for name in candidates
        if _work_comparison(
            validation[route][name].summary,
            validation[route][reference].summary,
            config,
        )["all_primary_axes_nonincrease"]
        and _work_comparison(
            validation[route][name].summary,
            validation[route][reference].summary,
            config,
        )["all_failure_latency_guards_nonincrease"]
    ]
    task_best = min(
        candidates,
        key=lambda name: (float(validation[route][name].summary["full_mse"]), name),
    )
    candidate = min(
        feasible or [task_best],
        key=lambda name: (float(validation[route][name].summary["full_mse"]), name),
    )
    return {
        "route": route,
        "reference": reference,
        "candidate": candidate,
        "task_best_candidate": task_best,
        "validation_work_feasible_candidates": sorted(feasible),
        "selected_candidate_was_validation_work_feasible": candidate in feasible,
        "strongest_reference_by_route": best_by_route,
    }


def _positions(coordinates: pd.DataFrame) -> list[dict[str, object]]:
    mapping = {
        str(int(row.moteid)): (float(row.x), float(row.y))
        for row in coordinates.itertuples(index=False)
    }
    if any(node not in mapping for node in EXPECTED_NODE_ROSTER):
        raise ValueError("Intel aggregate-link coordinates lack selected nodes")
    return [
        {"node_id": node, "x": mapping[node][0], "y": mapping[node][1], "unit": "meters"}
        for node in EXPECTED_NODE_ROSTER
    ]


def _sensing_edges(model) -> list[dict[str, object]]:
    diagonal = np.sqrt(np.diag(model.initial_covariance))
    rows = []
    for left in range(model.node_count):
        for right in range(left + 1, model.node_count):
            correlation = model.initial_covariance[left, right] / (diagonal[left] * diagonal[right])
            rows.append({
                "left": EXPECTED_NODE_ROSTER[left],
                "right": EXPECTED_NODE_ROSTER[right],
                "train_residual_correlation": float(correlation),
            })
    return rows


def _run_horizon(
    values: np.ndarray,
    observed: np.ndarray,
    ranges: Mapping[str, np.ndarray],
    matrix: SelectedPrrMatrix,
    coordinates: pd.DataFrame,
    config: Mapping[str, object],
    *,
    minutes: int,
) -> dict[str, object]:
    model_config = config["model"]
    model = fit_intel_event_model(
        values, observed, ranges["model_fit"], transform=str(config["task"]["transform"]),
        covariance_shrinkage=float(model_config["covariance_shrinkage"]),
        measurement_fraction=float(model_config["measurement_variance_fraction"]),
        minimum_variance=float(model_config["minimum_variance"]),
        minimum_pairs=int(model_config["minimum_pairs"]),
    )
    normalized = model.normalize(values, observed)
    calibration = fit_trigger_calibration(normalized, observed, ranges["trigger_fit"], model)
    static = greedy_covariance_nodes(
        model.initial_covariance, model.measurement_variance, range(model.node_count), 4
    )
    diagonal_static = greedy_covariance_nodes(
        np.diag(np.diag(model.initial_covariance)),
        model.measurement_variance,
        range(model.node_count),
        4,
    )
    fit_indices = np.concatenate((ranges["model_fit"], ranges["trigger_fit"]))
    fit_availability = observed[fit_indices].mean(axis=0)
    trees = tuple(
        choose_etx_tree(
            matrix,
            min_prr=float(config["routing"]["minimum_directed_prr"]),
            max_hops=int(max_hops),
        )
        for max_hops in config["routing"]["maximum_hops"]
    )
    block_steps = max(8, int(round(240 / minutes)))
    validation = _run_phase(
        values, observed, ranges["mechanism_select"], model, calibration, static,
        diagonal_static, fit_availability, trees, config, minutes=minutes,
        block_steps=block_steps,
    )
    audit = _run_phase(
        values, observed, ranges["consumed_audit"], model, calibration, static,
        diagonal_static, fit_availability, trees, config, minutes=minutes,
        block_steps=block_steps,
    )
    selection = _select(validation, config)
    route, candidate, reference = (
        selection["route"], selection["candidate"], selection["reference"]
    )
    candidate_run, reference_run = audit[route][candidate], audit[route][reference]
    common = common_mask_comparison(
        candidate_run.decoded, reference_run.decoded, values, observed, model
    )
    interval = _paired_interval(candidate_run.summary, reference_run.summary)
    work = _work_comparison(candidate_run.summary, reference_run.summary, config)
    decision = config["decision"]
    checks = {
        "validation_work_feasible": selection["selected_candidate_was_validation_work_feasible"],
        "full_gain": _gain(
            float(candidate_run.summary["full_mse"]),
            float(reference_run.summary["full_mse"]),
        ) >= float(decision["minimum_relative_full_gain"]),
        "common_unreported_gain": (
            common["intersection_unreported"]["relative_gain"]
            >= float(decision["minimum_relative_common_unreported_gain"])
        ),
        "native_effect": (
            float(reference_run.summary["native_rmse"])
            - float(candidate_run.summary["native_rmse"])
        ) >= float(decision["minimum_native_rmse_reduction"]),
        "positive_paired_interval": interval[0] > 0,
        "all_primary_work_axes_nonincrease": work["all_primary_axes_nonincrease"],
        "failure_latency_nonincrease": work["all_failure_latency_guards_nonincrease"],
        "same_sensing_ops": candidate_run.summary["sensing_ops"] == reference_run.summary["sensing_ops"],
        "same_full_denominator": (
            candidate_run.summary["denominators"]["full"]
            == reference_run.summary["denominators"]["full"]
        ),
    }
    reliable = audit[route]["event_r20__reliable_true_silence_ceiling"].summary
    return {
        "bin_minutes": minutes,
        "model": {
            "alpha": model.alpha,
            "bias": model.bias,
            "transform_mean": model.transform_mean,
            "transform_scale": model.transform_scale,
            "fit_pairs": model.fit_pairs,
            "full_covariance_static_nodes": list(static),
            "diagonal_covariance_static_nodes": list(diagonal_static),
            "fit_availability": list(map(float, fit_availability)),
            "trigger_thresholds": {
                str(rate): value for rate, value in calibration.thresholds.items()
            },
        },
        "graph_layers": {
            "physical_positions": _positions(coordinates),
            "sensing_correlation_edges": _sensing_edges(model),
            "radio_routes": [_tree_document(tree) for tree in trees],
            "information_flow": "stored_per_arm_under_network.interaction_edge_deliveries",
        },
        "validation_arms": {
            route_id: {name: run.summary for name, run in rows.items()}
            for route_id, rows in validation.items()
        },
        "audit_arms": {
            route_id: {name: run.summary for name, run in rows.items()}
            for route_id, rows in audit.items()
        },
        "selection": selection,
        "comparison": {
            "relative_full_gain": _gain(
                float(candidate_run.summary["full_mse"]),
                float(reference_run.summary["full_mse"]),
            ),
            "common_masks": common,
            "native_rmse_reduction": (
                float(reference_run.summary["native_rmse"])
                - float(candidate_run.summary["native_rmse"])
            ),
            "paired_four_hour_gain_interval_95": interval,
            "work": work,
            "reliable_true_silence_ceiling_mse": reliable["full_mse"],
            "selected_candidate_mse": candidate_run.summary["full_mse"],
            "selected_reference_mse": reference_run.summary["full_mse"],
        },
        "checks": checks,
        "passes": all(checks.values()),
    }


def run_intel_event_link_frontier(
    readings: pd.DataFrame,
    coordinates: pd.DataFrame,
    connectivity: pd.DataFrame,
    config: Mapping[str, object],
) -> dict[str, object]:
    expected_nodes = tuple(config["task"]["expected_node_roster"])
    source, task = config["source"], config["task"]
    start, stop = source["model_fit"][0], source["consumed_audit"][1]
    matrix = parse_selected_prr_matrix(connectivity, expected_nodes)
    horizons = []
    for minutes in task["bin_minutes"]:
        tensor = build_wall_clock_node_tensor(
            readings,
            channels=(task["channel"],),
            bin_minutes=int(minutes),
            plausibility_bounds={task["channel"]: tuple(task["plausible_range"])},
            node_ids=tuple(map(int, expected_nodes)),
            start=start,
            end=stop,
        )
        values, mask, timestamps, node_names, channels, metadata = tensor
        if set(node_names) != set(expected_nodes) or tuple(channels) != (task["channel"],):
            raise ValueError("Intel aggregate-link node or channel roster changed")
        order = np.asarray([node_names.index(node) for node in expected_nodes], dtype=np.int64)
        scalar_values = values[:, order, 0]
        scalar_mask = mask[:, order, 0].astype(bool)
        ranges = {key: _indices(timestamps, source[key]) for key in RANGE_KEYS}
        horizons.append({
            **_run_horizon(
                scalar_values, scalar_mask, ranges, matrix, coordinates, config,
                minutes=int(minutes),
            ),
            "clock_metadata": metadata,
        })
    all_pass = all(row["passes"] for row in horizons)
    task_checks = all(
        row["checks"][name]
        for row in horizons
        for name in ("full_gain", "common_unreported_gain", "native_effect", "positive_paired_interval")
    )
    if all_pass:
        decision = "INTEL_EVENT_AGGREGATE_LINK_SENSITIVITY_SUPPORTED_CONSUMED"
    elif task_checks:
        decision = "INTEL_EVENT_TASK_SURVIVES_AGGREGATE_LINK_WORK_REWORK"
    else:
        decision = "INTEL_EVENT_AGGREGATE_LINK_OR_ACCESS_REQUIRES_REWORK"
    return {
        "schema": "autorole.intel_event_aggregate_link_frontier_result.v1",
        "decision": decision,
        "horizons": horizons,
        "horizons_passing": sum(row["passes"] for row in horizons),
        "matrix_rows": len(horizons) * 2 * 2 * (
            len(reference_mechanisms()) + len(event_mechanisms())
        ),
        "boundaries": {
            "published_connectivity_is_aggregate_not_native_trace": True,
            "packet_outcomes_are_iid_sensitivity_draws_keyed_independently_of_arm_order": True,
            "per_hop_ack_does_not_create_end_to_end_source_feedback": True,
            "sender_actions_are_open_loop_to_transport": True,
            "received_only_listener_work_is_an_optimistic_lower_bound": True,
            "loss_weighted_silence_is_an_approximation_using_sink_received_cache": True,
            "current_availability_references_are_diagnostic_not_admission_eligible": True,
            "no_fresh_learner_role_energy_firmware_hardware_or_ui_claim": True,
        },
    }


__all__ = ["run_intel_event_link_frontier"]

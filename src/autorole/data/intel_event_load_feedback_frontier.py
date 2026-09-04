"""Intel root-cause matrix for load-aware routes and delayed delivery state."""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from autorole.data.intel_directed_link import DirectedDataTree, parse_selected_prr_matrix
from autorole.data.intel_event_ack_age import (
    ack_age_mechanisms,
    run_ack_age_mechanism,
)
from autorole.data.intel_event_attribution import (
    ActionTrace,
    build_action_trace,
    common_mask_comparison,
)
from autorole.data.intel_event_link_config import EXPECTED_NODE_ROSTER, RANGE_KEYS
from autorole.data.intel_event_link_frontier import (
    _gain,
    _indices,
    _paired_interval,
    _positions,
    _sensing_edges,
    _tree_document,
    _work_comparison,
)
from autorole.data.intel_event_link_mechanisms import (
    LinkMechanism,
    LinkMechanismRun,
    choose_etx_tree,
    run_link_mechanism,
)
from autorole.data.intel_event_mechanisms import fit_trigger_calibration
from autorole.data.intel_event_model import fit_intel_event_model, greedy_covariance_nodes
from autorole.data.intel_load_aware_tree import (
    ValidationRateCollectionTree,
    build_validation_rate_aware_collection_tree,
    end_to_end_delivery_probabilities,
)
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


ROUTE_FACTORS = (
    "minimum_total_etx_h4",
    "validation_rate_reliability35_load_h4",
    "unconstrained_load_h4_negative",
)
ADMISSION_ROUTES = ROUTE_FACTORS[:2]


def reference_mechanisms() -> tuple[LinkMechanism, ...]:
    return tuple(
        LinkMechanism(
            f"{selector}__retry1__{decoder}", selector, decoder, "received", 1,
            False, False, True, "deployable_sensitivity",
        )
        for selector in (
            "periodic_k4", "static_information_k4", "static_diagonal_information_k4"
        )
        for decoder in ("full", "diagonal")
    )


def _fit(
    values: np.ndarray,
    observed: np.ndarray,
    ranges: Mapping[str, np.ndarray],
    config: Mapping[str, object],
):
    model_config = config["model"]
    model = fit_intel_event_model(
        values,
        observed,
        ranges["model_fit"],
        transform=str(config["task"]["transform"]),
        covariance_shrinkage=float(model_config["covariance_shrinkage"]),
        measurement_fraction=float(model_config["measurement_variance_fraction"]),
        minimum_variance=float(model_config["minimum_variance"]),
        minimum_pairs=int(model_config["minimum_pairs"]),
    )
    normalized = model.normalize(values, observed)
    calibration = fit_trigger_calibration(
        normalized, observed, ranges["trigger_fit"], model
    )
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
    availability = observed[fit_indices].mean(axis=0)
    return model, normalized, calibration, static, diagonal_static, availability


def _reference_traces(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: np.ndarray,
    model,
    calibration,
    static: tuple[int, ...],
    diagonal_static: tuple[int, ...],
) -> dict[str, ActionTrace]:
    rows = {}
    for selector in (
        "periodic_k4", "static_information_k4", "static_diagonal_information_k4"
    ):
        rows[selector] = build_action_trace(
            normalized,
            observed,
            indices,
            model,
            calibration,
            diagonal_static if selector == "static_diagonal_information_k4" else static,
            selector,
            budget_count=4,
        )
    return rows


def _packet_rates(trace: ActionTrace) -> dict[str, float]:
    counts = np.zeros(len(EXPECTED_NODE_ROSTER), dtype=np.int64)
    for step in trace.steps:
        counts[np.asarray(step.selected, dtype=np.int64)] += 1
    return {
        node: float(counts[index] / len(trace.steps))
        for index, node in enumerate(EXPECTED_NODE_ROSTER)
    }


def _load_document(result: ValidationRateCollectionTree) -> dict[str, object]:
    return {
        "objective_order": list(result.objective_order),
        "maximum_expected_node_tx_bytes_per_step": result.maximum_expected_node_tx_bytes,
        "total_expected_tx_bytes_per_step": result.total_expected_tx_bytes,
        "path_summed_bidirectional_etx": result.total_bidirectional_etx,
        "canonical_parent_vector": list(result.canonical_parent_vector),
        "beam_width": result.beam_width,
        "states_expanded": result.states_expanded,
        "complete_trees_scored": result.complete_trees_scored,
        "optimizer_provenance": result.optimizer_provenance,
        "global_optimum_certified": result.global_optimum_certified,
        "reliability_constrained": result.reliability_constrained,
        "minimum_forward_delivery_ratio_to_floor": (
            result.minimum_forward_delivery_ratio_to_floor
        ),
        "minimum_reverse_delivery_ratio_to_floor": (
            result.minimum_reverse_delivery_ratio_to_floor
        ),
        "node_loads": [asdict(row) for row in result.node_loads],
    }


def _load_result_key(result: ValidationRateCollectionTree) -> tuple[object, ...]:
    return (
        result.maximum_expected_node_tx_bytes,
        result.total_expected_tx_bytes,
        result.total_bidirectional_etx,
        result.canonical_parent_vector,
        result.beam_width,
    )


def _best_load_route(
    matrix,
    rates: Mapping[str, float],
    routing: Mapping[str, object],
    root: str,
    delivery_floors: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[ValidationRateCollectionTree, tuple[ValidationRateCollectionTree, ...]]:
    candidates = tuple(
        build_validation_rate_aware_collection_tree(
            matrix,
            root=root,
            max_hops=4,
            packet_rates=rates,
            min_prr=float(routing["minimum_directed_prr"]),
            data_frame_bytes=int(routing["data_frame_bytes"]),
            ack_bytes=int(routing["ack_frame_bytes"]),
            max_retries=int(routing["max_retries"]),
            beam_width=int(width),
            delivery_probability_floors=delivery_floors,
        )
        for width in routing["load_tree_beam_widths"]
    )
    return min(candidates, key=_load_result_key), candidates


def _multibeam_document(
    selected: ValidationRateCollectionTree,
    candidates: Sequence[ValidationRateCollectionTree],
) -> dict[str, object]:
    document = _load_document(selected)
    document["fixed_multibeam"] = {
        "optimizer_provenance": (
            "deterministic_fixed_multibeam_best_completed_objective_not_global_optimum"
        ),
        "selected_beam_width": selected.beam_width,
        "selection_order": [*selected.objective_order, "beam_width_tie_break"],
        "candidates": [
            {
                "beam_width": row.beam_width,
                "maximum_expected_node_tx_bytes_per_step": (
                    row.maximum_expected_node_tx_bytes
                ),
                "total_expected_tx_bytes_per_step": row.total_expected_tx_bytes,
                "path_summed_bidirectional_etx": row.total_bidirectional_etx,
                "canonical_parent_vector": list(row.canonical_parent_vector),
                "states_expanded": row.states_expanded,
                "complete_trees_scored": row.complete_trees_scored,
            }
            for row in candidates
        ],
    }
    return document


def _build_routes(
    matrix,
    validation_trace: ActionTrace,
    config: Mapping[str, object],
) -> tuple[dict[str, DirectedDataTree], dict[str, object]]:
    routing = config["routing"]
    baseline = choose_etx_tree(
        matrix,
        min_prr=float(routing["minimum_directed_prr"]),
        max_hops=4,
    )
    rates = _packet_rates(validation_trace)
    delivery_floors = end_to_end_delivery_probabilities(
        baseline, max_retries=int(routing["max_retries"])
    )
    ratio = float(routing["reliability_floor_ratio"])
    scaled_floors = {
        node: (forward * ratio, reverse * ratio)
        for node, (forward, reverse) in delivery_floors.items()
    }
    constrained, constrained_candidates = _best_load_route(
        matrix, rates, routing, baseline.root, scaled_floors
    )
    unconstrained, unconstrained_candidates = _best_load_route(
        matrix, rates, routing, baseline.root
    )
    trees = {
        "minimum_total_etx_h4": baseline,
        "validation_rate_reliability35_load_h4": constrained.tree,
        "unconstrained_load_h4_negative": unconstrained.tree,
    }
    if tuple(trees) != ROUTE_FACTORS or len({tree.parent_edges for tree in trees.values()}) != 3:
        raise RuntimeError("Intel load/feedback route factors are not distinct")
    if len({tree.root for tree in trees.values()}) != 1:
        raise AssertionError("Intel load/feedback route factors changed the root")
    documents = {
        factor: {
            "factor": factor,
            "tree": _tree_document(tree),
            "validation_rate_optimizer": (
                None if factor == "minimum_total_etx_h4"
                else _multibeam_document(
                    constrained if factor == "validation_rate_reliability35_load_h4"
                    else unconstrained,
                    constrained_candidates
                    if factor == "validation_rate_reliability35_load_h4"
                    else unconstrained_candidates,
                )
            ),
        }
        for factor, tree in trees.items()
    }
    return trees, {
        "validation_event_r20_source_packet_rates": rates,
        "baseline_per_source_forward_reverse_delivery_probabilities": {
            node: list(delivery_floors[node]) for node in sorted(delivery_floors, key=int)
        },
        "constrained_route_floor_ratio": ratio,
        "routes": documents,
        "same_root_across_factors": True,
        "audit_outcomes_used": False,
    }


def _run_phase(
    values: np.ndarray,
    observed: np.ndarray,
    indices: np.ndarray,
    model,
    normalized: np.ndarray,
    calibration,
    static: tuple[int, ...],
    diagonal_static: tuple[int, ...],
    fit_availability: np.ndarray,
    trees: Mapping[str, DirectedDataTree],
    config: Mapping[str, object],
    *,
    minutes: int,
    block_steps: int,
) -> dict[str, dict[str, LinkMechanismRun]]:
    references, candidates = reference_mechanisms(), ack_age_mechanisms()
    if len(references) != 6 or len(candidates) != 11:
        raise AssertionError("Intel load/feedback mechanism roster changed")
    traces = _reference_traces(
        normalized, observed, indices, model, calibration, static, diagonal_static
    )
    transport = config["transport"]
    namespace = f"intel_event_load_feedback_v1__{minutes}min"
    rows: dict[str, dict[str, LinkMechanismRun]] = {}
    for factor, tree in trees.items():
        route_rows = {}
        for mechanism in references:
            route_rows[mechanism.id] = run_link_mechanism(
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
                outcome_namespace=namespace,
                payload_bytes=int(transport["measurement_payload_bytes"]),
                frame_overhead_bytes=int(transport["frame_overhead_bytes"]),
                ack_bytes=int(transport["ack_frame_bytes"]),
                bitrate_bps=int(transport["bitrate_bps"]),
                propagation_delay_us=int(transport["propagation_delay_us"]),
                ack_turnaround_us=int(transport["ack_turnaround_us"]),
                retry_backoff_us=int(transport["retry_backoff_us"]),
                deadline_us=int(transport["deadline_us"]),
                block_steps=block_steps,
                transport_key_schema="edge_v2",
            )
        for mechanism in candidates:
            route_rows[mechanism.id] = run_ack_age_mechanism(
                raw_values=values,
                observed=observed,
                indices=indices,
                model=model,
                calibration=calibration,
                tree=tree,
                node_ids=EXPECTED_NODE_ROSTER,
                fit_availability=fit_availability,
                mechanism=mechanism,
                transport_seed=int(transport["transport_seed"]),
                outcome_namespace=namespace,
                transport=transport,
                block_steps=block_steps,
            )
        rows[factor] = route_rows
    return rows


def _select(
    validation: Mapping[str, Mapping[str, LinkMechanismRun]],
    config: Mapping[str, object],
) -> dict[str, object]:
    references = {row.id for row in reference_mechanisms()}
    candidates = {row.id for row in ack_age_mechanisms() if row.admission_eligible}
    reference_route, reference = min(
        ((route, name) for route in ADMISSION_ROUTES for name in references),
        key=lambda key: (float(validation[key[0]][key[1]].summary["full_mse"]), key),
    )
    reference_row = validation[reference_route][reference].summary
    feasible = []
    for route in ADMISSION_ROUTES:
        for name in candidates:
            work = _work_comparison(validation[route][name].summary, reference_row, config)
            if work["all_primary_axes_nonincrease"] and work[
                "all_failure_latency_guards_nonincrease"
            ]:
                feasible.append((route, name))
    task_best = min(
        ((route, name) for route in ADMISSION_ROUTES for name in candidates),
        key=lambda key: (float(validation[key[0]][key[1]].summary["full_mse"]), key),
    )
    candidate_route, candidate = min(
        feasible or [task_best],
        key=lambda key: (float(validation[key[0]][key[1]].summary["full_mse"]), key),
    )
    return {
        "reference_route": reference_route,
        "reference": reference,
        "candidate_route": candidate_route,
        "candidate": candidate,
        "task_best_candidate_route": task_best[0],
        "task_best_candidate": task_best[1],
        "validation_work_feasible_candidates": [list(row) for row in sorted(feasible)],
        "selected_candidate_was_validation_work_feasible": (
            (candidate_route, candidate) in feasible
        ),
    }


def _run_horizon(
    values: np.ndarray,
    observed: np.ndarray,
    ranges: Mapping[str, np.ndarray],
    matrix,
    coordinates: pd.DataFrame,
    config: Mapping[str, object],
    *,
    minutes: int,
) -> dict[str, object]:
    model, normalized, calibration, static, diagonal_static, availability = _fit(
        values, observed, ranges, config
    )
    validation_event = build_action_trace(
        normalized, observed, ranges["mechanism_select"], model, calibration,
        static, "event_r20", budget_count=4,
    )
    trees, route_design = _build_routes(matrix, validation_event, config)
    block_steps = max(8, int(round(240 / minutes)))
    validation = _run_phase(
        values, observed, ranges["mechanism_select"], model, normalized,
        calibration, static, diagonal_static, availability, trees, config,
        minutes=minutes, block_steps=block_steps,
    )
    audit = _run_phase(
        values, observed, ranges["consumed_audit"], model, normalized,
        calibration, static, diagonal_static, availability, trees, config,
        minutes=minutes, block_steps=block_steps,
    )
    selection = _select(validation, config)
    candidate = audit[selection["candidate_route"]][selection["candidate"]]
    reference = audit[selection["reference_route"]][selection["reference"]]
    common = common_mask_comparison(
        candidate.decoded, reference.decoded, values, observed, model
    )
    interval = _paired_interval(candidate.summary, reference.summary)
    work = _work_comparison(candidate.summary, reference.summary, config)
    decision = config["decision"]
    checks = {
        "validation_work_feasible": selection[
            "selected_candidate_was_validation_work_feasible"
        ],
        "full_gain": _gain(
            float(candidate.summary["full_mse"]), float(reference.summary["full_mse"])
        ) >= float(decision["minimum_relative_full_gain"]),
        "common_unreported_gain": common["intersection_unreported"]["relative_gain"]
        >= float(decision["minimum_relative_common_unreported_gain"]),
        "native_effect": float(reference.summary["native_rmse"])
        - float(candidate.summary["native_rmse"])
        >= float(decision["minimum_native_rmse_reduction"]),
        "positive_paired_interval": interval[0] > 0,
        "all_primary_work_axes_nonincrease": work["all_primary_axes_nonincrease"],
        "failure_latency_nonincrease": work["all_failure_latency_guards_nonincrease"],
        "same_sensing_ops": candidate.summary["sensing_ops"]
        == reference.summary["sensing_ops"],
        "same_full_denominator": candidate.summary["denominators"]["full"]
        == reference.summary["denominators"]["full"],
    }
    route_effects = {
        route: {
            "event_none_full_mse": audit[route]["event_r20_none__full"].summary[
                "full_mse"
            ],
            "event_none_full_maximum_node_tx_bytes": audit[route][
                "event_r20_none__full"
            ].summary["network"]["maximum_per_node"]["tx_bytes"],
            "event_none_full_total_tx_bytes": audit[route][
                "event_r20_none__full"
            ].summary["network"]["tx_bytes"],
        }
        for route in ROUTE_FACTORS
    }
    return {
        "bin_minutes": minutes,
        "model": {
            "alpha": model.alpha,
            "bias": model.bias,
            "fit_pairs": model.fit_pairs,
            "full_covariance_static_nodes": list(static),
            "diagonal_covariance_static_nodes": list(diagonal_static),
            "fit_availability": list(map(float, availability)),
            "trigger_thresholds": {
                str(rate): value for rate, value in calibration.thresholds.items()
            },
        },
        "graph_layers": {
            "physical_positions": _positions(coordinates),
            "sensing_correlation_edges": _sensing_edges(model),
            "radio_route_design": route_design,
            "information_flow": "stored_per_arm_under_network.forward.interaction_edge_deliveries",
        },
        "validation_arms": {
            route: {name: run.summary for name, run in rows.items()}
            for route, rows in validation.items()
        },
        "audit_arms": {
            route: {name: run.summary for name, run in rows.items()}
            for route, rows in audit.items()
        },
        "selection": selection,
        "comparison": {
            "relative_full_gain": _gain(
                float(candidate.summary["full_mse"]), float(reference.summary["full_mse"])
            ),
            "common_masks": common,
            "native_rmse_reduction": float(reference.summary["native_rmse"])
            - float(candidate.summary["native_rmse"]),
            "paired_four_hour_gain_interval_95": interval,
            "work": work,
        },
        "route_effects": route_effects,
        "checks": checks,
        "passes": all(checks.values()),
    }


def run_intel_event_load_feedback_frontier(
    readings: pd.DataFrame,
    coordinates: pd.DataFrame,
    connectivity: pd.DataFrame,
    config: Mapping[str, object],
) -> dict[str, object]:
    expected = tuple(config["task"]["expected_node_roster"])
    source, task = config["source"], config["task"]
    matrix = parse_selected_prr_matrix(connectivity, expected)
    horizons = []
    for minutes in task["bin_minutes"]:
        tensor = build_wall_clock_node_tensor(
            readings,
            channels=(task["channel"],),
            bin_minutes=int(minutes),
            plausibility_bounds={task["channel"]: tuple(task["plausible_range"])},
            node_ids=tuple(map(int, expected)),
            start=source["model_fit"][0],
            end=source["consumed_audit"][1],
        )
        values, mask, timestamps, names, channels, metadata = tensor
        if set(names) != set(expected) or tuple(channels) != (task["channel"],):
            raise ValueError("Intel load/feedback node or channel roster changed")
        order = np.asarray([names.index(node) for node in expected], dtype=np.int64)
        ranges = {key: _indices(timestamps, source[key]) for key in RANGE_KEYS}
        row = _run_horizon(
            values[:, order, 0], mask[:, order, 0].astype(bool), ranges,
            matrix, coordinates, config, minutes=int(minutes),
        )
        horizons.append({**row, "clock_metadata": metadata})
    passes = all(row["passes"] for row in horizons)
    task_survives = all(
        row["checks"][name]
        for row in horizons
        for name in ("full_gain", "common_unreported_gain", "positive_paired_interval")
    )
    decision = (
        "INTEL_EVENT_LOAD_FEEDBACK_SENSITIVITY_SUPPORTED_CONSUMED"
        if passes
        else (
            "INTEL_EVENT_TASK_SURVIVES_LOAD_FEEDBACK_WORK_REWORK"
            if task_survives
            else "INTEL_EVENT_LOAD_FEEDBACK_MECHANISMS_REJECTED_OR_REWORK"
        )
    )
    return {
        "schema": "autorole.intel_event_load_feedback_frontier_result.v1",
        "decision": decision,
        "horizons": horizons,
        "horizons_passing": sum(row["passes"] for row in horizons),
        "matrix_rows": len(horizons) * 2 * len(ROUTE_FACTORS) * (
            len(reference_mechanisms()) + len(ack_age_mechanisms())
        ),
        "boundaries": {
            "published_connectivity_is_aggregate_not_native_trace": True,
            "edge_keyed_measurement_and_receipt_outcomes_are_shared_across_routes": True,
            "routes_use_validation_rates_and_public_prr_without_audit_outcomes": True,
            "receipts_are_delayed_paid_application_feedback_not_hop_acks": True,
            "feedback_listener_primary_is_causally_scheduled_from_local_participation": True,
            "no_fresh_learner_role_energy_firmware_hardware_or_ui_claim": True,
        },
    }


__all__ = [
    "ROUTE_FACTORS",
    "ADMISSION_ROUTES",
    "reference_mechanisms",
    "run_intel_event_load_feedback_frontier",
]

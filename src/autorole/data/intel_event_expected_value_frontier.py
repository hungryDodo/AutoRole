"""Multi-seed Intel event reporting with static delivery and hotspot prices."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from autorole.data.intel_directed_link import DirectedDataTree, parse_selected_prr_matrix
from autorole.data.intel_event_attribution import (
    ActionTrace,
    build_action_trace,
    common_mask_comparison,
)
from autorole.data.intel_event_link_config import EXPECTED_NODE_ROSTER, RANGE_KEYS
from autorole.data.intel_event_link_frontier import (
    _gain,
    _indices,
    _positions,
    _sensing_edges,
    _tree_document,
)
from autorole.data.intel_event_link_mechanisms import (
    LinkMechanism,
    LinkMechanismRun,
    choose_etx_tree,
    run_link_mechanism,
)
from autorole.data.intel_event_load_feedback_frontier import _fit, _reference_traces
from autorole.data.intel_event_rate_control import (
    build_token_bucket_event_trace,
    validation_logical_transmit_hotspot,
)
from autorole.data.intel_load_aware_tree import end_to_end_delivery_probabilities
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


PRIMARY_REFERENCE = "periodic_k4__diagonal"
PRIMARY_CANDIDATE = "event_r20_joint_expected_value__diagonal"
DESIGN_MECHANISMS = (
    PRIMARY_REFERENCE,
    "static_information_k4__diagonal",
    "static_diagonal_information_k4__diagonal",
    "event_r20_base__diagonal",
    "event_r20_delivery_probability__diagonal",
    "event_r20_hotspot_price__diagonal",
    PRIMARY_CANDIDATE,
    "event_r20_hotspot_token_bucket_negative__diagonal",
    "event_r20_attempt_h4_work_negative__diagonal",
    "periodic_k4__full_decoder_negative",
    "event_r20_base__full_decoder_negative",
)
CONFIRMATION_MECHANISMS = (PRIMARY_REFERENCE, PRIMARY_CANDIDATE)


def _mechanism(name: str) -> LinkMechanism:
    decoder = "full" if "full_decoder_negative" in name else "diagonal"
    if name.startswith("periodic_k4"):
        source = "periodic_k4"
    elif name.startswith("static_diagonal_information_k4"):
        source = "static_diagonal_information_k4"
    elif name.startswith("static_information_k4"):
        source = "static_information_k4"
    else:
        source = "event_r20"
    return LinkMechanism(
        name, source, decoder, "received", 1, False, False, True,
        "deployable_sensitivity",
    )


def _action_traces(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: np.ndarray,
    model,
    calibration,
    static: tuple[int, ...],
    diagonal_static: tuple[int, ...],
    tree: DirectedDataTree,
    hotspot,
    config: Mapping[str, object],
) -> tuple[dict[str, ActionTrace], dict[str, object]]:
    references = _reference_traces(
        normalized, observed, indices, model, calibration, static, diagonal_static
    )
    base = build_action_trace(
        normalized, observed, indices, model, calibration, static,
        "event_r20", budget_count=4,
    )
    probabilities = end_to_end_delivery_probabilities(tree, max_retries=1)
    nonroot = np.asarray([
        probabilities[node][0] for node in EXPECTED_NODE_ROSTER if node != tree.root
    ])
    median = float(np.median(nonroot))
    exponent = float(config["trigger_design"]["delivery_probability_exponent"])
    delivery = np.asarray([
        1.0 if node == tree.root else max(1.0, (median / probabilities[node][0]) ** exponent)
        for node in EXPECTED_NODE_ROSTER
    ])
    hotspot_price = np.ones(model.node_count, dtype=np.float64)
    hotspot_price[np.asarray(hotspot.limited_source_indices, dtype=np.int64)] = float(
        config["trigger_design"]["hotspot_price"]
    )
    joint = np.maximum(delivery, hotspot_price)
    delivery_trace = build_action_trace(
        normalized, observed, indices, model, calibration, static, "event_r20",
        budget_count=4, event_threshold_multipliers=delivery,
    )
    hotspot_trace = build_action_trace(
        normalized, observed, indices, model, calibration, static, "event_r20",
        budget_count=4, event_threshold_multipliers=hotspot_price,
    )
    joint_trace = build_action_trace(
        normalized, observed, indices, model, calibration, static, "event_r20",
        budget_count=4, event_threshold_multipliers=joint,
    )
    token = build_token_bucket_event_trace(
        normalized, observed, indices, model, calibration,
        limited_source_indices=hotspot.limited_source_indices,
        token_rate_per_step=0.20, token_capacity=2,
    )
    attempt = build_action_trace(
        normalized, observed, indices, model, calibration, static, "event_r20",
        budget_count=4, heartbeat_max_age=4,
    )
    traces = {
        PRIMARY_REFERENCE: references["periodic_k4"],
        "static_information_k4__diagonal": references["static_information_k4"],
        "static_diagonal_information_k4__diagonal": references[
            "static_diagonal_information_k4"
        ],
        "event_r20_base__diagonal": base,
        "event_r20_delivery_probability__diagonal": delivery_trace,
        "event_r20_hotspot_price__diagonal": hotspot_trace,
        PRIMARY_CANDIDATE: joint_trace,
        "event_r20_hotspot_token_bucket_negative__diagonal": token.trace,
        "event_r20_attempt_h4_work_negative__diagonal": attempt,
        "periodic_k4__full_decoder_negative": references["periodic_k4"],
        "event_r20_base__full_decoder_negative": base,
    }
    if tuple(traces) != DESIGN_MECHANISMS:
        raise AssertionError("Intel expected-value mechanism roster changed")
    action_rows = {}
    for name, trace in traces.items():
        offered = 0
        for step in trace.steps:
            for index in step.selected:
                source = EXPECTED_NODE_ROSTER[index]
                if source != tree.root and hotspot.node_id in tree.path_for(source).nodes[:-1]:
                    offered += 1
        action_rows[name] = {
            "action_sha256": trace.action_sha256,
            "reports": trace.reports,
            "steady_reports": trace.steady_reports,
            "hotspot_logical_transmit_opportunities": offered,
        }
    action_rows["event_r20_hotspot_token_bucket_negative__diagonal"][
        "suppressed_trigger_opportunities"
    ] = token.suppressed_trigger_opportunities
    return traces, {
        "hotspot": {
            "node_id": hotspot.node_id,
            "validation_logical_transmit_opportunities": (
                hotspot.logical_transmit_opportunities
            ),
            "limited_sources": [
                EXPECTED_NODE_ROSTER[index]
                for index in hotspot.limited_source_indices
            ],
            "provenance": hotspot.provenance,
        },
        "forward_delivery_probability": {
            node: probabilities[node][0] for node in EXPECTED_NODE_ROSTER
        },
        "median_nonroot_forward_delivery_probability": median,
        "delivery_price": list(map(float, delivery)),
        "hotspot_price": list(map(float, hotspot_price)),
        "joint_price": list(map(float, joint)),
        "actions": action_rows,
    }


def _run_one(
    trace: ActionTrace,
    mechanism: LinkMechanism,
    tree: DirectedDataTree,
    values: np.ndarray,
    observed: np.ndarray,
    model,
    calibration,
    availability: np.ndarray,
    transport: Mapping[str, object],
    seed: int,
    namespace: str,
    block_steps: int,
) -> LinkMechanismRun:
    return run_link_mechanism(
        raw_values=values, observed=observed, model=model, calibration=calibration,
        source_trace=trace, source_trace_id=mechanism.source_trace_id, tree=tree,
        node_ids=EXPECTED_NODE_ROSTER, fit_availability=availability,
        mechanism=mechanism, transport_seed=seed, outcome_namespace=namespace,
        payload_bytes=int(transport["measurement_payload_bytes"]),
        frame_overhead_bytes=int(transport["frame_overhead_bytes"]),
        ack_bytes=int(transport["ack_frame_bytes"]),
        bitrate_bps=int(transport["bitrate_bps"]),
        propagation_delay_us=int(transport["propagation_delay_us"]),
        ack_turnaround_us=int(transport["ack_turnaround_us"]),
        retry_backoff_us=int(transport["retry_backoff_us"]),
        deadline_us=int(transport["deadline_us"]), block_steps=block_steps,
        transport_key_schema="edge_v2",
    )


def _run_rows(
    *,
    cohort: str,
    phase: str,
    seeds: Sequence[int],
    roster: Sequence[str],
    traces: Mapping[str, ActionTrace],
    tree: DirectedDataTree,
    values: np.ndarray,
    observed: np.ndarray,
    model,
    calibration,
    availability: np.ndarray,
    transport: Mapping[str, object],
    namespace: str,
    block_steps: int,
) -> list[dict[str, object]]:
    rows = []
    for seed in seeds:
        runs = {
            name: _run_one(
                traces[name], _mechanism(name), tree, values, observed, model,
                calibration, availability, transport, int(seed), namespace, block_steps,
            )
            for name in roster
        }
        reference = runs[PRIMARY_REFERENCE]
        for name in roster:
            comparison = common_mask_comparison(
                runs[name].decoded, reference.decoded, values, observed, model
            )["intersection_unreported"]
            rows.append({
                "cohort": cohort,
                "phase": phase,
                "transport_seed": int(seed),
                "mechanism": name,
                "summary": runs[name].summary,
                "intersection_unreported_vs_periodic": comparison,
            })
    return rows


def _network_axis(summary: Mapping[str, object], name: str) -> float:
    network = summary["network"]
    if name == "maximum_node_tx_bytes":
        return float(network["maximum_per_node"]["tx_bytes"])
    if name == "maximum_node_rx_bytes":
        return float(network["maximum_per_node"]["rx_bytes"])
    return float(network[name])


def _aggregate(
    rows: Sequence[Mapping[str, object]],
    candidate: str,
    reference: str,
    seeds: Sequence[int],
    decision: Mapping[str, object],
) -> dict[str, object]:
    by_key = {
        (int(row["transport_seed"]), str(row["mechanism"])): row for row in rows
    }
    if len(by_key) != len(rows) or any(
        (int(seed), mechanism) not in by_key
        for seed in seeds
        for mechanism in (candidate, reference)
    ):
        raise ValueError("Intel expected-value comparison roster is incomplete or duplicated")
    pairs = [(by_key[(int(seed), candidate)], by_key[(int(seed), reference)]) for seed in seeds]
    candidate_mse = np.asarray([float(left["summary"]["full_mse"]) for left, _ in pairs])
    reference_mse = np.asarray([float(right["summary"]["full_mse"]) for _, right in pairs])
    seed_gains = 1.0 - candidate_mse / reference_mse
    common_candidate_sse = common_reference_sse = 0.0
    common_n = 0
    for left, _ in pairs:
        common = left["intersection_unreported_vs_periodic"]
        common_candidate_sse += float(common["candidate_mse"]) * int(common["n"])
        common_reference_sse += float(common["reference_mse"]) * int(common["n"])
        common_n += int(common["n"])
    axes = {}
    for name in decision["mean_work_nonincrease_axes"]:
        left = float(np.mean([_network_axis(row["summary"], name) for row, _ in pairs]))
        right = float(np.mean([_network_axis(row["summary"], name) for _, row in pairs]))
        axes[name] = {
            "candidate_mean": left,
            "reference_mean": right,
            "ratio": left / right if right else (1.0 if left == 0 else math.inf),
            "nonincrease": left <= right,
        }
    absolute_failures = {
        "candidate_mean": float(np.mean([
            row["summary"]["network"]["deadline_failures"] for row, _ in pairs
        ])),
        "reference_mean": float(np.mean([
            row["summary"]["network"]["deadline_failures"] for _, row in pairs
        ])),
    }
    absolute_failures["nonincrease"] = (
        absolute_failures["candidate_mean"] <= absolute_failures["reference_mean"]
    )
    full_gain = 1.0 - float(candidate_mse.mean() / reference_mse.mean())
    common_gain = 1.0 - common_candidate_sse / common_reference_sse
    native_reduction = float(np.mean([
        right["summary"]["native_rmse"] - left["summary"]["native_rmse"]
        for left, right in pairs
    ]))
    return {
        "candidate": candidate,
        "reference": reference,
        "transport_seeds": list(map(int, seeds)),
        "mean_full_mse": float(candidate_mse.mean()),
        "reference_mean_full_mse": float(reference_mse.mean()),
        "relative_full_gain": full_gain,
        "seed_relative_full_gains": list(map(float, seed_gains)),
        "seeds_with_at_least_15_percent_gain": int(np.sum(seed_gains >= 0.15)),
        "positive_seed_gains": int(np.sum(seed_gains > 0.0)),
        "seed_gain_range": [float(seed_gains.min()), float(seed_gains.max())],
        "relative_common_unreported_gain": common_gain,
        "common_unreported_denominator": common_n,
        "mean_native_rmse_reduction_c": native_reduction,
        "mean_work": axes,
        "all_mean_work_axes_nonincrease": all(row["nonincrease"] for row in axes.values()),
        "mean_absolute_deadline_failures": absolute_failures,
        "conditional_failure_diagnostics": {
            "candidate_mean_rate": float(np.mean([
                row["summary"]["network"]["deadline_failure_rate"] for row, _ in pairs
            ])),
            "reference_mean_rate": float(np.mean([
                row["summary"]["network"]["deadline_failure_rate"] for _, row in pairs
            ])),
            "candidate_mean_maximum_source_rate": float(np.mean([
                row["summary"]["network"]["maximum_source_deadline_failure_rate"]
                for row, _ in pairs
            ])),
            "reference_mean_maximum_source_rate": float(np.mean([
                row["summary"]["network"]["maximum_source_deadline_failure_rate"]
                for _, row in pairs
            ])),
        },
        "same_sensing_and_full_denominator": all(
            left["summary"]["sensing_ops"] == right["summary"]["sensing_ops"]
            and left["summary"]["denominators"]["full"]
            == right["summary"]["denominators"]["full"]
            for left, right in pairs
        ),
    }


def _horizon(
    values: np.ndarray,
    observed: np.ndarray,
    ranges: Mapping[str, np.ndarray],
    matrix,
    coordinates: pd.DataFrame,
    base_config: Mapping[str, object],
    config: Mapping[str, object],
    *,
    minutes: int,
) -> dict[str, object]:
    model, normalized, calibration, static, diagonal_static, availability = _fit(
        values, observed, ranges, base_config
    )
    tree = choose_etx_tree(
        matrix,
        min_prr=float(base_config["routing"]["minimum_directed_prr"]),
        max_hops=4,
    )
    validation_event = build_action_trace(
        normalized, observed, ranges["mechanism_select"], model, calibration,
        static, "event_r20", budget_count=4,
    )
    hotspot = validation_logical_transmit_hotspot(
        validation_event, tree, EXPECTED_NODE_ROSTER
    )
    action_sets, action_design = {}, {}
    for phase in ("mechanism_select", "consumed_audit"):
        traces, document = _action_traces(
            normalized, observed, ranges[phase], model, calibration, static,
            diagonal_static, tree, hotspot, config,
        )
        action_sets[phase], action_design[phase] = traces, document
    namespace = f"intel_event_load_feedback_v1__{minutes}min"
    block_steps = max(8, int(round(240 / minutes)))
    design_rows = []
    for phase in config["design_matrix"]["phases"]:
        design_rows.extend(_run_rows(
            cohort="design", phase=str(phase),
            seeds=config["transport_outcomes"]["design_seeds"],
            roster=DESIGN_MECHANISMS, traces=action_sets[str(phase)], tree=tree,
            values=values, observed=observed, model=model, calibration=calibration,
            availability=availability, transport=base_config["transport"],
            namespace=namespace, block_steps=block_steps,
        ))
    confirmation_rows = _run_rows(
        cohort="sealed_transport_confirmation", phase="consumed_audit",
        seeds=config["transport_outcomes"]["sealed_confirmation_seeds"],
        roster=CONFIRMATION_MECHANISMS, traces=action_sets["consumed_audit"],
        tree=tree, values=values, observed=observed, model=model,
        calibration=calibration, availability=availability,
        transport=base_config["transport"], namespace=namespace,
        block_steps=block_steps,
    )
    decision = config["decision"]
    design_comparisons = {
        phase: {
            name: _aggregate(
                [row for row in design_rows if row["phase"] == phase],
                name, PRIMARY_REFERENCE,
                config["transport_outcomes"]["design_seeds"], decision,
            )
            for name in DESIGN_MECHANISMS if name != PRIMARY_REFERENCE
        }
        for phase in config["design_matrix"]["phases"]
    }
    comparison = _aggregate(
        confirmation_rows, PRIMARY_CANDIDATE, PRIMARY_REFERENCE,
        config["transport_outcomes"]["sealed_confirmation_seeds"], decision,
    )
    checks = {
        "relative_full_gain": comparison["relative_full_gain"]
        >= float(decision["minimum_relative_full_gain"]),
        "relative_common_unreported_gain": comparison[
            "relative_common_unreported_gain"
        ] >= float(decision["minimum_relative_common_unreported_gain"]),
        "seed_win_count": comparison["seeds_with_at_least_15_percent_gain"]
        >= int(decision["minimum_seed_wins_of_8"]),
        "positive_mean_native_effect": comparison["mean_native_rmse_reduction_c"] > 0,
        "mean_work_nonincrease": comparison["all_mean_work_axes_nonincrease"],
        "absolute_deadline_failures_nonincrease": comparison[
            "mean_absolute_deadline_failures"
        ]["nonincrease"],
        "same_sensing_and_denominator": comparison[
            "same_sensing_and_full_denominator"
        ],
    }
    return {
        "bin_minutes": minutes,
        "graph_layers": {
            "physical_positions": _positions(coordinates),
            "sensing_correlation_edges": _sensing_edges(model),
            "radio_tree": _tree_document(tree),
        },
        "model": {
            "alpha": model.alpha,
            "bias": model.bias,
            "full_covariance_static_nodes": list(static),
            "diagonal_covariance_static_nodes": list(diagonal_static),
        },
        "action_design": action_design,
        "design_rows": design_rows,
        "design_comparisons": design_comparisons,
        "sealed_transport_confirmation_rows": confirmation_rows,
        "sealed_transport_confirmation": comparison,
        "checks": checks,
        "passes": all(checks.values()),
    }


def run_intel_event_expected_value_frontier(
    readings: pd.DataFrame,
    coordinates: pd.DataFrame,
    connectivity: pd.DataFrame,
    base_config: Mapping[str, object],
    config: Mapping[str, object],
) -> dict[str, object]:
    expected = tuple(base_config["task"]["expected_node_roster"])
    matrix = parse_selected_prr_matrix(connectivity, expected)
    horizons = []
    for minutes in config["design_matrix"]["horizons_minutes"]:
        tensor = build_wall_clock_node_tensor(
            readings, channels=(base_config["task"]["channel"],),
            bin_minutes=int(minutes),
            plausibility_bounds={
                base_config["task"]["channel"]: tuple(base_config["task"]["plausible_range"])
            },
            node_ids=tuple(map(int, expected)),
            start=base_config["source"]["model_fit"][0],
            end=base_config["source"]["consumed_audit"][1],
        )
        values, mask, timestamps, names, channels, metadata = tensor
        if set(names) != set(expected) or tuple(channels) != (base_config["task"]["channel"],):
            raise ValueError("Intel expected-value node or channel roster changed")
        order = np.asarray([names.index(node) for node in expected], dtype=np.int64)
        ranges = {
            key: _indices(timestamps, base_config["source"][key]) for key in RANGE_KEYS
        }
        row = _horizon(
            values[:, order, 0], mask[:, order, 0].astype(bool), ranges,
            matrix, coordinates, base_config, config, minutes=int(minutes),
        )
        horizons.append({**row, "clock_metadata": metadata})
    passes = all(row["passes"] for row in horizons)
    matrix_rows = sum(
        len(row["design_rows"]) + len(row["sealed_transport_confirmation_rows"])
        for row in horizons
    )
    if matrix_rows != int(config["limits"]["total_expected_rows"]):
        raise AssertionError("Intel expected-value matrix row count changed")
    return {
        "schema": "autorole.intel_event_expected_value_frontier_result.v1",
        "decision": (
            "INTEL_EVENT_EXPECTED_VALUE_PATH_PRICE_SUPPORTED_CONSUMED_TRANSPORT_SENSITIVITY"
            if passes else "INTEL_EVENT_EXPECTED_VALUE_PATH_PRICE_REWORK_OR_REJECT"
        ),
        "horizons": horizons,
        "horizons_passing": sum(row["passes"] for row in horizons),
        "matrix_rows": matrix_rows,
        "boundaries": {
            "task_data_were_already_consumed": True,
            "confirmation_is_fresh_only_for_aggregate_iid_transport_outcomes": True,
            "public_connectivity_is_not_a_native_packet_trace": True,
            "all_available_nodes_sense": True,
            "actions_use_only_local_samples_and_static_validation_prices": True,
            "conditional_failure_rates_are_reported_not_optimized_post_outcome": True,
            "no_role_energy_firmware_hardware_deployment_or_ui_claim": True,
        },
    }


__all__ = [
    "CONFIRMATION_MECHANISMS",
    "DESIGN_MECHANISMS",
    "PRIMARY_CANDIDATE",
    "PRIMARY_REFERENCE",
    "run_intel_event_expected_value_frontier",
]

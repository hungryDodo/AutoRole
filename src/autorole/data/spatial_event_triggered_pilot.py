"""Bounded fit/validation pilot for local event-triggered reporter renewal."""

from __future__ import annotations

from dataclasses import replace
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
    _validate_source,
    validate_reporter_lease_config,
)
from autorole.data.spatial_event_reporter_lease_phase import (
    validate_reporter_lease_phase_config,
)
from autorole.data.spatial_event_task import PreparedSpatialSource, generate_event_plan
from autorole.data.spatial_event_triggered_config import validate_event_triggered_config
from autorole.data.spatial_event_triggered_fit import fit_event_trigger_delta
from autorole.data.spatial_event_triggered_gate import evaluate_event_triggered_gate
from autorole.data.spatial_event_triggered_protocol import (
    TriggeredProtocolResult,
    run_event_triggered_pair,
)


def _attach_triggered(
    row: dict[str, Any], result: TriggeredProtocolResult, nodes: int
) -> None:
    row.update(
        {
            "admission_eligible": True,
            "privileged": False,
            "work": {
                "low_rate_sensing_attempts": len(result.requested_actions) * nodes,
                **result.work["totals"],
            },
            "maximum_per_node_transport_work": result.work["maximum_per_node"],
            "per_node_transport_work_sha256": result.work["per_node_sha256"],
            "uplink_transport_work": result.uplink_work["totals"],
            "uplink_per_node_transport_work_sha256": result.uplink_work["per_node_sha256"],
            "assignment_transport_work": result.assignment_work["totals"],
            "rich_sensing_requests": result.rich_sensing_requests,
            "rich_sensing_realized": result.rich_sensing_realized,
            "assignment_failures": result.assignment_failures,
            "integer_adds": result.integer_adds,
            "integer_multiplies": result.integer_multiplies,
            "integer_compares": result.integer_compares,
            "p95_uplink_latency_us": float(np.percentile(result.uplink_latencies_us, 95)),
            "p95_assignment_latency_us": float(
                np.percentile(result.assignment_latencies_us, 95)
            ),
            "local_trigger_events": result.local_trigger_events,
            "local_update_deliveries": result.local_update_deliveries,
            "decision_updates": result.decision_updates,
            "maximum_cache_entries": result.maximum_cache_entries,
            "shared_trigger_trace_sha256": result.shared_trigger_trace_sha256,
            "persistent_sink_state": result.persistent_sink_state,
        }
    )


def _fixed_protocols(
    codes: np.ndarray,
    tree: object,
    coords: np.ndarray,
    *,
    k: int,
    static: tuple[int, ...],
    sentinels: tuple[int, ...],
    base: Mapping[str, Any],
    seed: int,
) -> tuple[tuple[str, object], ...]:
    identity = np.arange(len(coords), dtype=np.int64)
    roster = (
        ("cadence_1_spatial_moment_tree", "cadence_1_spatial_moment_tree", 1),
        ("fixed_8_spatial_moment_tree", "leased_spatial_moment_tree", 8),
        ("fixed_8_exact_tree_topk", "leased_exact_tree_topk", 8),
        ("fixed_8_fixed_sentinel_tracker", "leased_fixed_sentinel_tracker", 8),
    )
    return tuple(
        (
            arm,
            _protocol(
                protocol_arm,
                codes,
                tree,
                coords,
                k=k,
                static=static,
                sentinels=sentinels,
                cadence=cadence,
                base=base,
                profile="no_loss",
                seed=seed,
                wrong=identity,
            ),
        )
        for arm, protocol_arm, cadence in roster
    )


def run_event_triggered_pilot(
    source: PreparedSpatialSource,
    config: Mapping[str, Any],
    phase: Mapping[str, Any],
    lease: Mapping[str, Any],
    base: Mapping[str, Any],
    parent: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_event_triggered_config(config)
    validate_reporter_lease_phase_config(phase)
    validate_reporter_lease_config(lease)
    base = validate_finite_hop_config(base)
    _validate_source(source)
    fit = fit_event_trigger_delta(source, config, base, parent)
    selected = fit["selected_delta_code"]
    if selected is None:
        return {
            "schema": config["schema"],
            "task_id": config["task_id"],
            "fit": fit,
            "cases": [],
            "gate": {"decision": "REJECT_LOCAL_TRIGGER_BEFORE_VALIDATION"},
            "test_partition_used": False,
            "boundaries": dict(config["boundaries"]),
        }
    event = parent["event_process"]
    calibration_plans = tuple(
        generate_event_plan(
            source.coords_xy,
            len(source.native_background),
            source.sigma_m,
            float(base["pilot_matrix"]["amplitude_sigma"]),
            event,
            seed=int(seed),
        )
        for seed in config["fit"]["event_seeds"]
    )
    cases: list[dict[str, Any]] = []
    graph_rows = []
    for cell in config["validation"]["effective_cells"]:
        roster, coords, k, tree, static, sentinels = _cell_assets(
            source, base, parent, cell, calibration_plans
        )
        graph_rows.append(
            {
                "density": cell["density"],
                "budget_id": cell["budget_id"],
                "nodes": len(roster),
                "budget_k": k,
                "maximum_tree_hops": tree.maximum_depth,
                "coordinate_sha256": tree.coordinate_sha256,
                "radio_graph_sha256": tree.radio_graph_sha256,
                "data_tree_sha256": tree.data_tree_sha256,
            }
        )
        wrong_permutation = np.random.default_rng(
            int(event["wrong_coordinate_seed"]) + len(roster)
        ).permutation(len(roster))
        wrong_coords = coords[wrong_permutation]
        steps = len(source.native_background) - 1
        static_actions = tuple(static for _ in range(steps))
        round_actions = tuple(
            tuple((step * k + offset) % len(roster) for offset in range(k))
            for step in range(steps)
        )
        for phase_offset in config["validation"]["phase_offsets"]:
            shifted = {
                **event,
                "first_start_step": int(event["first_start_step"]) + int(phase_offset),
            }
            for seed in config["validation"]["event_seeds"]:
                plan = generate_event_plan(
                    source.coords_xy,
                    len(source.native_background),
                    source.sigma_m,
                    float(base["pilot_matrix"]["amplitude_sigma"]),
                    shifted,
                    seed=int(seed),
                )
                codes = one_byte_scores(
                    source.native_background[:, roster] + plan.signal[:, roster],
                    source.availability[:, roster],
                )
                transport_seed = int(seed) + int(base["transport"]["transport_seed_offset"])
                identity = {
                    "source_id": "freiburg_weather",
                    "phase_offset": int(phase_offset),
                    "first_start_step": shifted["first_start_step"],
                    "density": cell["density"],
                    "budget_id": cell["budget_id"],
                    "budget_k": k,
                    "roster_nodes": len(roster),
                    "event_seed": int(seed),
                    "transport_profile": "no_loss",
                    "selected_delta_code": int(selected),
                }
                for arm, actions in (
                    ("static_fit", static_actions),
                    ("round_robin", round_actions),
                ):
                    row = _evaluate(arm, actions, actions, plan, source, roster, k)
                    row.update(
                        {
                            **identity,
                            "admission_eligible": True,
                            "privileged": False,
                            "work": {
                                "low_rate_sensing_attempts": steps * len(roster),
                                **_zero_work(len(roster))["totals"],
                            },
                            "rich_sensing_requests": steps * k,
                            "rich_sensing_realized": steps * k,
                            "assignment_failures": 0,
                        }
                    )
                    cases.append(row)
                for arm, result in _fixed_protocols(
                    codes,
                    tree,
                    coords,
                    k=k,
                    static=static,
                    sentinels=sentinels,
                    base=base,
                    seed=transport_seed,
                ):
                    row = _evaluate(
                        arm,
                        result.requested_actions,
                        result.realized_actions,
                        plan,
                        source,
                        roster,
                        k,
                    )
                    _attach_protocol(row, result, len(roster))
                    row.update(identity)
                    cases.append(row)
                pair = run_event_triggered_pair(
                    codes,
                    tree,
                    coords,
                    k=k,
                    static=static,
                    trigger_code=int(config["local_trigger"]["active_threshold_code"]),
                    delta_code=int(selected),
                    maximum_silence_steps=int(
                        config["local_trigger"]["maximum_silence_while_active_steps"]
                    ),
                    cache_ttl_steps=int(config["sink_state"]["cache_ttl_steps"]),
                    transport_config=base["transport"],
                    loss_config=base["transport"]["profiles"]["no_loss"],
                    seed=transport_seed,
                )
                wrong_pair = run_event_triggered_pair(
                    codes,
                    tree,
                    wrong_coords,
                    k=k,
                    static=static,
                    trigger_code=int(config["local_trigger"]["active_threshold_code"]),
                    delta_code=int(selected),
                    maximum_silence_steps=int(
                        config["local_trigger"]["maximum_silence_while_active_steps"]
                    ),
                    cache_ttl_steps=int(config["sink_state"]["cache_ttl_steps"]),
                    transport_config=base["transport"],
                    loss_config=base["transport"]["profiles"]["no_loss"],
                    seed=transport_seed,
                )
                if (
                    pair.persistent.shared_trigger_trace_sha256
                    != wrong_pair.persistent.shared_trigger_trace_sha256
                    or pair.persistent.uplink_work != wrong_pair.persistent.uplink_work
                ):
                    raise ValueError("wrong-coordinate arm changed its triggered uplink")
                triggered = (
                    pair.persistent,
                    pair.reset_state,
                    replace(wrong_pair.persistent, arm="event_triggered_wrong_coordinate"),
                )
                for result in triggered:
                    row = _evaluate(
                        result.arm,
                        result.requested_actions,
                        result.realized_actions,
                        plan,
                        source,
                        roster,
                        k,
                    )
                    _attach_triggered(row, result, len(roster))
                    row.update(identity)
                    cases.append(row)
    return {
        "schema": config["schema"],
        "task_id": config["task_id"],
        "development_only": True,
        "consumed_validation_replay": True,
        "test_partition_used": False,
        "fit": fit,
        "selected_delta_code": selected,
        "source_calibration": source.calibration,
        "graph_layers": graph_rows,
        "cases": cases,
        "gate": evaluate_event_triggered_gate(cases, config),
        "boundaries": dict(config["boundaries"]),
    }


__all__ = ["run_event_triggered_pilot"]

"""Paired validation gate for event-triggered reporter renewal."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_reporter_lease import _relative_gain
from autorole.data.spatial_event_triggered_config import TRIGGER_ARMS


def _frame_bytes(row: Mapping[str, Any]) -> int:
    work = row["work"]
    return int(work["tx_frame_bytes"]) + int(work["rx_frame_bytes"])


def _route_metrics_pass(row: Mapping[str, Any], gate: Mapping[str, Any]) -> bool:
    return bool(
        row["cadence_1_opportunity_positive"]
        and row["task_gain"] >= gate["minimum_task_gain_vs_whole_static_reference"]
        and row["cadence_1_gain_retained"] >= gate["minimum_cadence_1_gain_retained"]
        and row["frame_reduction_vs_cadence_1"]
        >= gate["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
        and row["task_gain_vs_best_fixed_8_control"]
        >= gate["minimum_task_gain_vs_best_fixed_8_control"]
        and row["frame_byte_ratio_vs_best_fixed_8_control"]
        <= gate["maximum_frame_byte_ratio_vs_same_best_fixed_8_control"]
        and row["gain_over_wrong_coordinates"] >= gate["minimum_gain_over_wrong_coordinates"]
    )


def _same_uplink(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    fields = (
        "shared_trigger_trace_sha256",
        "uplink_transport_work",
        "uplink_per_node_transport_work_sha256",
        "local_trigger_events",
        "local_update_deliveries",
    )
    return all(left[name] == right[name] for name in fields)


def evaluate_event_triggered_gate(
    cases: list[dict[str, Any]], config: Mapping[str, Any]
) -> dict[str, Any]:
    gate = config["gate"]
    keys = ("phase_offset", "density", "budget_id", "event_seed")
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in cases:
        key = tuple(row[name] for name in keys)
        if row["arm"] in grouped.setdefault(key, {}):
            raise ValueError("event-triggered validation contains a duplicate arm")
        grouped[key][row["arm"]] = row
    if (
        len(grouped) != config["validation"]["expected_case_groups"]
        or len(cases) != len(grouped) * len(TRIGGER_ARMS)
    ):
        raise ValueError("event-triggered validation group count changed")
    comparisons = []
    fixed_dominance = 0
    for key, arms in sorted(grouped.items()):
        if set(arms) != set(TRIGGER_ARMS):
            raise ValueError("event-triggered validation case lacks a frozen arm")
        if len({int(row["active_target_steps"]) for row in arms.values()}) != 1:
            raise ValueError("event-triggered arm denominators differ")
        candidate = arms["event_triggered_persistent"]
        reset = arms["event_triggered_reset_state"]
        wrong = arms["event_triggered_wrong_coordinate"]
        if not _same_uplink(candidate, reset) or not _same_uplink(candidate, wrong):
            raise ValueError("event-triggered paired arms do not share their exact uplink")
        reference = min(
            (arms[name] for name in ("static_fit", "round_robin")),
            key=lambda row: (row["mean_loss"], row["arm"]),
        )
        direct = arms["cadence_1_spatial_moment_tree"]
        fixed = min(
            (
                arms[name]
                for name in (
                    "fixed_8_spatial_moment_tree",
                    "fixed_8_exact_tree_topk",
                    "fixed_8_fixed_sentinel_tracker",
                )
            ),
            key=lambda row: (row["mean_loss"], row["arm"]),
        )
        task_gain = _relative_gain(reference["mean_loss"], candidate["mean_loss"])
        direct_gain = _relative_gain(reference["mean_loss"], direct["mean_loss"])
        fixed_dominance += int(
            fixed["mean_loss"] <= candidate["mean_loss"]
            and _frame_bytes(fixed) <= _frame_bytes(candidate)
        )
        removed_gain = (
            (reset["mean_loss"] - candidate["mean_loss"])
            / (reference["mean_loss"] - candidate["mean_loss"])
            if reference["mean_loss"] > candidate["mean_loss"]
            else -1.0
        )
        row = {
            **dict(zip(keys, key, strict=True)),
            "reference_arm": reference["arm"],
            "reference_loss": reference["mean_loss"],
            "candidate_loss": candidate["mean_loss"],
            "reset_loss": reset["mean_loss"],
            "task_gain": task_gain,
            "cadence_1_opportunity_positive": direct_gain > 0.0,
            "cadence_1_gain_retained": task_gain / direct_gain if direct_gain > 0.0 else -1.0,
            "frame_reduction_vs_cadence_1": (
                1.0 - _frame_bytes(candidate) / max(_frame_bytes(direct), 1)
            ),
            "best_fixed_8_control": fixed["arm"],
            "best_fixed_8_loss": fixed["mean_loss"],
            "task_gain_vs_best_fixed_8_control": _relative_gain(
                fixed["mean_loss"], candidate["mean_loss"]
            ),
            "frame_byte_ratio_vs_best_fixed_8_control": (
                _frame_bytes(candidate) / max(_frame_bytes(fixed), 1)
            ),
            "gain_over_wrong_coordinates": _relative_gain(
                wrong["mean_loss"], candidate["mean_loss"]
            ),
            "persistent_state_removed_gain": removed_gain,
            "candidate_frame_bytes": _frame_bytes(candidate),
            "active_target_steps": candidate["active_target_steps"],
        }
        row["route_passed"] = _route_metrics_pass(row, gate)
        row["state_passed"] = bool(
            row["route_passed"]
            and removed_gain >= gate["minimum_persistent_state_removed_gain"]
        )
        comparisons.append(row)
    metrics = (
        "task_gain",
        "cadence_1_gain_retained",
        "frame_reduction_vs_cadence_1",
        "task_gain_vs_best_fixed_8_control",
        "frame_byte_ratio_vs_best_fixed_8_control",
        "gain_over_wrong_coordinates",
        "persistent_state_removed_gain",
    )
    phase_rows = []
    for phase_offset in config["validation"]["phase_offsets"]:
        seed_rows = []
        for seed in config["validation"]["event_seeds"]:
            local = [
                row
                for row in comparisons
                if row["phase_offset"] == phase_offset and row["event_seed"] == seed
            ]
            if len(local) != gate["cells_per_seed"]:
                raise ValueError("event-triggered phase/seed lacks an effective cell")
            means = {name: float(np.mean([row[name] for row in local])) for name in metrics}
            route_cells = sum(row["route_passed"] for row in local)
            state_cells = sum(row["state_passed"] for row in local)
            route_passed = bool(
                route_cells >= gate["minimum_passing_cells_per_seed"]
                and _route_metrics_pass(
                    {**means, "cadence_1_opportunity_positive": True},
                    gate,
                )
            )
            state_passed = bool(
                route_passed
                and state_cells >= gate["minimum_passing_cells_per_seed"]
                and means["persistent_state_removed_gain"]
                >= gate["minimum_persistent_state_removed_gain"]
            )
            seed_rows.append(
                {
                    "event_seed": int(seed),
                    **means,
                    "route_passing_cells": route_cells,
                    "state_passing_cells": state_cells,
                    "route_passed": route_passed,
                    "state_passed": state_passed,
                }
            )
        means = {name: float(np.mean([row[name] for row in seed_rows])) for name in metrics}
        route_seeds = sum(row["route_passed"] for row in seed_rows)
        state_seeds = sum(row["state_passed"] for row in seed_rows)
        route_passed = bool(
            route_seeds >= gate["minimum_passing_seeds_per_phase"]
            and _route_metrics_pass(
                {**means, "cadence_1_opportunity_positive": True},
                gate,
            )
        )
        state_passed = bool(
            route_passed
            and state_seeds >= gate["minimum_passing_seeds_per_phase"]
            and means["persistent_state_removed_gain"]
            >= gate["minimum_persistent_state_removed_gain"]
        )
        phase_rows.append(
            {
                "phase_offset": int(phase_offset),
                **means,
                "route_passing_seeds": route_seeds,
                "state_passing_seeds": state_seeds,
                "route_passed": route_passed,
                "state_passed": state_passed,
                "seed_rows": seed_rows,
            }
        )
    aggregate = {name: float(np.mean([row[name] for row in phase_rows])) for name in metrics}
    route_phases = sum(row["route_passed"] for row in phase_rows)
    state_phases = sum(row["state_passed"] for row in phase_rows)
    route_passed = bool(
        route_phases >= gate["minimum_passing_phases"]
        and _route_metrics_pass(
            {**aggregate, "cadence_1_opportunity_positive": True},
            gate,
        )
    )
    state_passed = bool(
        route_passed
        and state_phases >= gate["minimum_passing_phases"]
        and aggregate["persistent_state_removed_gain"]
        >= gate["minimum_persistent_state_removed_gain"]
    )
    decision = (
        "GO_EVENT_TRIGGERED_PERSISTENT_CONTROLLER"
        if state_passed
        else "GO_EVENT_TRIGGERED_DIRECT_DROP_PERSISTENT_STATE_CLAIM"
        if route_passed
        else "REJECT_EVENT_TRIGGERED_RENEWAL_COMPARE_DISTRIBUTED_WAKE"
    )
    return {
        "decision": decision,
        "comparison_rows": comparisons,
        "phase_rows": phase_rows,
        "primary_means": aggregate,
        "route_passing_phases": route_phases,
        "state_passing_phases": state_phases,
        "required_passing_phases": gate["minimum_passing_phases"],
        "route_passed": route_passed,
        "persistent_state_passed": state_passed,
        "fixed_control_dominance_cells": fixed_dominance,
        "total_comparison_cells": len(comparisons),
    }


__all__ = ["evaluate_event_triggered_gate"]

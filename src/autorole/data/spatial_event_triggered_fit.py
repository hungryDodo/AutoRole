"""Fit-only threshold selection for local event-triggered reporter renewal."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_finite_hop import _evaluate, validate_finite_hop_config
from autorole.data.spatial_event_protocols import one_byte_scores
from autorole.data.spatial_event_reporter_lease import (
    _cell_assets,
    _protocol,
    _relative_gain,
    _validate_source,
)
from autorole.data.spatial_event_task import PreparedSpatialSource, generate_event_plan
from autorole.data.spatial_event_triggered_config import validate_event_triggered_config
from autorole.data.spatial_event_triggered_protocol import run_event_triggered_pair


def _frame_bytes(result: object) -> int:
    totals = result.work["totals"]  # type: ignore[attr-defined]
    return int(totals["tx_frame_bytes"]) + int(totals["rx_frame_bytes"])


def fit_event_trigger_delta(
    source: PreparedSpatialSource,
    config: Mapping[str, Any],
    base: Mapping[str, Any],
    parent: Mapping[str, Any],
) -> dict[str, Any]:
    """Select the largest local delta using only synthetic fit tapes."""
    config = validate_event_triggered_config(config)
    base = validate_finite_hop_config(base)
    _validate_source(source)
    fit = config["fit"]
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
        for seed in fit["event_seeds"]
    )
    fit_source = replace(source, availability=np.ones_like(source.availability, dtype=bool))
    rows: list[dict[str, Any]] = []
    for cell in config["validation"]["effective_cells"]:
        roster, coords, k, tree, static, sentinels = _cell_assets(
            source, base, parent, cell, calibration_plans
        )
        wrong = np.arange(len(roster), dtype=np.int64)
        steps = len(source.native_background) - 1
        static_actions = tuple(static for _ in range(steps))
        round_actions = tuple(
            tuple((step * k + offset) % len(roster) for offset in range(k))
            for step in range(steps)
        )
        for phase_offset in fit["phase_offsets"]:
            shifted = {
                **event,
                "first_start_step": int(event["first_start_step"]) + int(phase_offset),
            }
            for seed in fit["event_seeds"]:
                plan = generate_event_plan(
                    source.coords_xy,
                    len(source.native_background),
                    source.sigma_m,
                    float(base["pilot_matrix"]["amplitude_sigma"]),
                    shifted,
                    seed=int(seed),
                )
                codes = one_byte_scores(
                    plan.signal[:, roster], np.ones_like(plan.signal[:, roster], dtype=bool)
                )
                static_loss = _evaluate(
                    "static_fit", static_actions, static_actions, plan, fit_source, roster, k
                )["mean_loss"]
                round_loss = _evaluate(
                    "round_robin", round_actions, round_actions, plan, fit_source, roster, k
                )["mean_loss"]
                reference_arm, reference_loss = min(
                    (("static_fit", static_loss), ("round_robin", round_loss)),
                    key=lambda row: (row[1], row[0]),
                )
                transport_seed = int(seed) + int(base["transport"]["transport_seed_offset"])
                direct = _protocol(
                    "cadence_1_spatial_moment_tree",
                    codes,
                    tree,
                    coords,
                    k=k,
                    static=static,
                    sentinels=sentinels,
                    cadence=1,
                    base=base,
                    profile="no_loss",
                    seed=transport_seed,
                    wrong=wrong,
                )
                direct_loss = _evaluate(
                    "cadence_1_spatial_moment_tree",
                    direct.requested_actions,
                    direct.realized_actions,
                    plan,
                    fit_source,
                    roster,
                    k,
                )["mean_loss"]
                direct_gain = _relative_gain(reference_loss, direct_loss)
                for delta in fit["delta_code_candidates"]:
                    pair = run_event_triggered_pair(
                        codes,
                        tree,
                        coords,
                        k=k,
                        static=static,
                        trigger_code=int(config["local_trigger"]["active_threshold_code"]),
                        delta_code=int(delta),
                        maximum_silence_steps=int(
                            config["local_trigger"]["maximum_silence_while_active_steps"]
                        ),
                        cache_ttl_steps=int(config["sink_state"]["cache_ttl_steps"]),
                        transport_config=base["transport"],
                        loss_config=base["transport"]["profiles"]["no_loss"],
                        seed=transport_seed,
                    )
                    candidate = pair.persistent
                    candidate_loss = _evaluate(
                        candidate.arm,
                        candidate.requested_actions,
                        candidate.realized_actions,
                        plan,
                        fit_source,
                        roster,
                        k,
                    )["mean_loss"]
                    candidate_gain = _relative_gain(reference_loss, candidate_loss)
                    rows.append(
                        {
                            "density": cell["density"],
                            "budget_id": cell["budget_id"],
                            "phase_offset": int(phase_offset),
                            "event_seed": int(seed),
                            "delta_code": int(delta),
                            "reference_arm": reference_arm,
                            "reference_loss": reference_loss,
                            "direct_loss": direct_loss,
                            "candidate_loss": candidate_loss,
                            "cadence_1_opportunity_positive": direct_gain > 0.0,
                            "task_gain_retained": (
                                candidate_gain / direct_gain if direct_gain > 0.0 else -1.0
                            ),
                            "frame_byte_reduction_vs_cadence_1": (
                                1.0 - _frame_bytes(candidate) / max(_frame_bytes(direct), 1)
                            ),
                            "local_trigger_events": candidate.local_trigger_events,
                        }
                    )
    candidate_rows = []
    metric_names = ("task_gain_retained", "frame_byte_reduction_vs_cadence_1")
    for delta in fit["delta_code_candidates"]:
        phase_rows = []
        for phase_offset in fit["phase_offsets"]:
            seed_rows = []
            for seed in fit["event_seeds"]:
                local = [
                    row
                    for row in rows
                    if row["delta_code"] == delta
                    and row["phase_offset"] == phase_offset
                    and row["event_seed"] == seed
                ]
                if len(local) != fit["cells_per_seed"]:
                    raise ValueError("event-trigger fit seed lacks an effective cell")
                means = {
                    name: float(np.mean([row[name] for row in local])) for name in metric_names
                }
                passing_cells = sum(
                    row["cadence_1_opportunity_positive"]
                    and row["task_gain_retained"]
                    >= fit["minimum_task_gain_retained_vs_cadence_1"]
                    and row["frame_byte_reduction_vs_cadence_1"]
                    >= fit["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
                    for row in local
                )
                passed = (
                    passing_cells >= fit["minimum_passing_cells_per_seed"]
                    and means["task_gain_retained"]
                    >= fit["minimum_task_gain_retained_vs_cadence_1"]
                    and means["frame_byte_reduction_vs_cadence_1"]
                    >= fit["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
                )
                seed_rows.append(
                    {
                        "event_seed": int(seed),
                        **means,
                        "passing_cells": passing_cells,
                        "passed": passed,
                    }
                )
            means = {
                name: float(np.mean([row[name] for row in seed_rows]))
                for name in metric_names
            }
            phase_rows.append(
                {
                    "phase_offset": int(phase_offset),
                    **means,
                    "passing_fit_seeds": sum(row["passed"] for row in seed_rows),
                    "seed_rows": seed_rows,
                    "passed": (
                        sum(row["passed"] for row in seed_rows)
                        >= fit["minimum_passing_fit_seeds_per_phase"]
                        and means["task_gain_retained"]
                        >= fit["minimum_task_gain_retained_vs_cadence_1"]
                        and means["frame_byte_reduction_vs_cadence_1"]
                        >= fit["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
                    ),
                }
            )
        aggregate = {
            name: float(np.mean([row[name] for row in phase_rows])) for name in metric_names
        }
        candidate_rows.append(
            {
                "delta_code": int(delta),
                **aggregate,
                "passing_fit_phases": sum(row["passed"] for row in phase_rows),
                "phase_rows": phase_rows,
            }
        )
    eligible = [
        row
        for row in candidate_rows
        if row["passing_fit_phases"] >= fit["minimum_passing_fit_phases"]
        and row["task_gain_retained"] >= fit["minimum_task_gain_retained_vs_cadence_1"]
        and row["frame_byte_reduction_vs_cadence_1"]
        >= fit["minimum_tx_plus_rx_frame_reduction_vs_cadence_1"]
    ]
    return {
        "selected_delta_code": max(
            (row["delta_code"] for row in eligible), default=None
        ),
        "candidate_rows": candidate_rows,
        "fit_rows": rows,
        "validation_outcomes_used": False,
    }


__all__ = ["fit_event_trigger_delta"]

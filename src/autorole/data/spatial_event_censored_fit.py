"""Fit-only diagnostic for the Freiburg censored-score belief route."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_censored_belief import (
    CensoredBeliefModel,
    fit_conditional_mean_model,
    make_expiry_model,
    run_censored_belief_protocol,
)
from autorole.data.spatial_event_finite_hop import _evaluate, _ideal_tracker_actions
from autorole.data.spatial_event_protocols import one_byte_scores
from autorole.data.spatial_event_reporter_lease import _cell_assets, _validate_source
from autorole.data.spatial_event_task import PreparedSpatialSource, generate_event_plan


FIT_SEEDS = (202609201, 202609211, 202609219)
PHASES = tuple(range(8))
CELLS = (
    ("native_full", "fixed_k_4", 4),
    ("native_full", "fixed_fraction_20pct", 8),
    ("geometry_farthest_half", "fixed_k_4", 4),
)
CANDIDATES = ("deterministic_expiry", "fit_conditional_mean")


def _cells(rows: object) -> tuple[tuple[str, str, int], ...]:
    if not isinstance(rows, list):
        return ()
    try:
        return tuple(
            (str(row["density"]), str(row["budget_id"]), int(row["expected_k"]))
            for row in rows
        )
    except (KeyError, TypeError, ValueError):
        return ()


def validate_censored_fit_config(config: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(config)
    if (
        value.get("schema") != "autorole.spatial-event-censored-belief-fit-diagnostic.v1"
        or value.get("task_id") != "freiburg-moving-event-censored-score-belief-fit-v1"
        or any(
            not isinstance(value.get(name), Mapping)
            for name in (
                "parents", "information_cut", "trigger", "fit", "assignment", "gate",
                "work", "boundaries",
            )
        )
    ):
        raise ValueError("censored fit schema, task, or section roster changed")
    parents = value["parents"]
    expected_parents = {
        "trigger_config": (
            "configs/tasks/spatial_event_triggered_renewal_pilot.yaml",
            "1b0bb2700373450a497b7469e7f2330f245a8bf6557563162ed105e375ac05e1",
        ),
        "finite_hop_config": (
            "configs/tasks/spatial_event_finite_hop_pilot.yaml",
            "6976f8ff425bf4dfd8f519dd00cff1076a3465cca8eda2999fdf0f4acf1a2917",
        ),
        "task_config": (
            "configs/tasks/spatial_event_opportunity_pilot.yaml",
            "e556afb77536031761d57389052d25a0292a6f23359bf7bb692a9ff855e2a822",
        ),
    }
    for name, (path, digest) in expected_parents.items():
        row = parents.get(name)
        if not isinstance(row, Mapping) or row.get("path") != path or row.get("sha256") != digest:
            raise ValueError("censored fit parent config identity changed")
    result = parents.get("trigger_result")
    if not isinstance(result, Mapping) or result != {
        "path": "outputs/p1r_spatial/spatial_event_triggered_renewal_pilot_v1.json",
        "sha256": "1174e1619f466a60e740143c116d6b8bdaf93afc70e8431bbe6b4e49310b0b46",
        "evidence_id": "autorole-p1r-spatial-event-triggered-renewal-v1-20260902",
        "decision": "REJECT_EVENT_TRIGGERED_RENEWAL_COMPARE_DISTRIBUTED_WAKE",
    }:
        raise ValueError("censored fit parent result identity changed")
    info = value["information_cut"]
    if (
        info.get("target") != "reporter_set_for_t_plus_1"
        or tuple(info.get("observed_at_t", ())) != (
            "delivered_uint8_score_or_known_silence_for_each_scheduled_node_slot",
            "last_transmitted_score", "time_since_last_transmission", "native_coordinates",
            "train_fit_conditional_mean_table",
        )
        or tuple(info.get("forbidden", ())) != (
            "hidden_current_score_when_silent", "native_validation_value",
            "target_step_event_signal", "event_center", "future_value", "sealed_test_value",
            "hidden_transport_outcome",
        )
        or info.get("no_loss_only") is not True
        or info.get("loss_or_unscheduled_silence_is_ambiguous_and_rejected") is not True
    ):
        raise ValueError("censored fit information cut changed")
    trigger = value["trigger"]
    if trigger != {
        "inherited_selected_delta_code": 64,
        "active_threshold_code": 51,
        "maximum_silence_steps": 8,
        "exact_parent_sender_rule": True,
    }:
        raise ValueError("censored fit trigger changed")
    fit = value["fit"]
    if (
        tuple(fit.get("event_seeds", ())) != FIT_SEEDS
        or tuple(fit.get("phase_offsets", ())) != PHASES
        or _cells(fit.get("effective_cells")) != CELLS
        or fit.get("background") != "train_resampled_innovation_only"
        or fit.get("availability") != "native_validation_mask_without_native_values"
        or int(fit.get("expected_cases", 0)) != 72
        or any(fit.get(name) is not False for name in (
            "native_validation_values_used", "validation_event_seeds_used", "test_partition_used",
        ))
    ):
        raise ValueError("censored fit matrix or data boundary changed")
    if (
        tuple(value.get("candidates", ())) != CANDIDATES
        or value.get("selection_rule") != (
            "Among candidates meeting every aggregate guard, maximize the minimum phase-level "
            "task gain, then minimize mean task loss, reporter-set change rate, and model name."
        )
        or value.get("no_successor_threshold_search") is not True
    ):
        raise ValueError("censored fit candidate roster changed")
    assignment = value["assignment"]
    if (
        assignment.get("change_only") is not True
        or assignment.get("changed_nodes_receive_explicit_activate_or_deactivate_unicast")
        is not True
        or assignment.get("unchanged_set_sends_no_assignment") is not True
        or assignment.get("always_announce_same_action_ablation")
        != "validation_only_if_fit_passes"
    ):
        raise ValueError("censored fit assignment protocol changed")
    gate = value["gate"]
    expected_gate = {
        "minimum_task_gain_vs_whole_static_reference": 0.10,
        "minimum_direct_opportunity_vs_whole_static_reference": 0.15,
        "minimum_direct_gain_retained": 0.80,
        "maximum_reporter_set_change_rate": 0.25,
        "minimum_passing_phases": 7,
        "phase_count": 8,
    }
    if (
        any(float(gate.get(name, -1)) != expected for name, expected in expected_gate.items())
        or gate.get("require_all_three_cells_per_seed") is not True
        or gate.get("require_full_active_step_denominators") is not True
        or gate.get("validation_replay_only_if_fit_passes") is not True
    ):
        raise ValueError("censored fit gate changed")
    work = value["work"]
    if work != {
        "trigger_payload_bytes": 1,
        "change_command_payload_bytes": 1,
        "scheduled_silence_receive_window_charged_on_every_hop": True,
        "report_frame_bytes_and_scheduled_receive_window_separately": True,
        "never_call_modeled_work_energy": True,
    }:
        raise ValueError("censored fit work accounting changed")
    boundaries = value["boundaries"]
    true_fields = ("development_only", "fit_only", "synthetic_event_truth", "native_coordinates")
    false_fields = (
        "native_event_claim", "native_validation_values_used", "sealed_test_used",
        "measured_radio_or_energy", "role_necessity_claim", "learner_or_simulator_used",
        "firmware_or_hardware_used",
    )
    if (
        any(boundaries.get(name) is not True for name in true_fields)
        or any(boundaries.get(name) is not False for name in false_fields)
        or value.get("output_json")
        != "outputs/p1r_spatial/spatial_event_censored_belief_fit_diagnostic_v1.json"
    ):
        raise ValueError("censored fit claim boundary or output changed")
    return value


@dataclass(frozen=True)
class _Case:
    density: str
    budget_id: str
    phase: int
    seed: int
    plan: object
    roster: np.ndarray
    coords: np.ndarray
    k: int
    tree: object
    static: tuple[int, ...]
    codes: np.ndarray


def _model_rows(models: tuple[CensoredBeliefModel, ...]) -> dict[str, dict[str, object]]:
    return {model.kind: model.summary() for model in models}


def _gain(reference: float, candidate: float) -> float:
    return (reference - candidate) / max(reference, 1e-12)


def _fit_codes(source: PreparedSpatialSource, plan: object, roster: np.ndarray) -> np.ndarray:
    """Project only train-resampled background; native validation values are deliberately absent."""

    signal = np.asarray(plan.signal)  # type: ignore[attr-defined]
    return one_byte_scores(
        source.resampled_background[:, roster] + signal[:, roster],
        source.availability[:, roster],
    )


def _summarize_candidate(
    name: str, rows: list[dict[str, Any]], gate: Mapping[str, Any]
) -> dict[str, Any]:
    phase_rows = []
    for phase in PHASES:
        local = [row for row in rows if row["candidate"] == name and row["phase_offset"] == phase]
        if len(local) != len(FIT_SEEDS) * len(CELLS):
            raise ValueError("censored fit candidate lacks a complete phase matrix")
        means = {
            field: float(np.mean([row[field] for row in local]))
            for field in (
                "task_gain", "direct_opportunity", "direct_gain_retained",
                "reporter_set_change_rate", "candidate_loss", "frame_bytes",
                "scheduled_receive_window_us",
            )
        }
        passed = bool(
            means["task_gain"] >= gate["minimum_task_gain_vs_whole_static_reference"]
            and means["direct_opportunity"]
            >= gate["minimum_direct_opportunity_vs_whole_static_reference"]
            and means["direct_gain_retained"] >= gate["minimum_direct_gain_retained"]
            and means["reporter_set_change_rate"] <= gate["maximum_reporter_set_change_rate"]
        )
        phase_rows.append({"phase_offset": phase, **means, "passed": passed})
    aggregate = {
        field: float(np.mean([row[field] for row in phase_rows]))
        for field in (
            "task_gain", "direct_opportunity", "direct_gain_retained",
            "reporter_set_change_rate", "candidate_loss", "frame_bytes",
            "scheduled_receive_window_us",
        )
    }
    passing = sum(row["passed"] for row in phase_rows)
    aggregate_pass = bool(
        passing >= gate["minimum_passing_phases"]
        and aggregate["task_gain"] >= gate["minimum_task_gain_vs_whole_static_reference"]
        and aggregate["direct_opportunity"]
        >= gate["minimum_direct_opportunity_vs_whole_static_reference"]
        and aggregate["direct_gain_retained"] >= gate["minimum_direct_gain_retained"]
        and aggregate["reporter_set_change_rate"]
        <= gate["maximum_reporter_set_change_rate"]
    )
    return {
        "candidate": name,
        **aggregate,
        "passing_phases": passing,
        "phase_rows": phase_rows,
        "passed": aggregate_pass,
    }


def run_censored_fit_diagnostic(
    source: PreparedSpatialSource, config: Mapping[str, Any],
    base: Mapping[str, Any], task: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_censored_fit_config(config)
    _validate_source(source)
    fit = config["fit"]
    event = task["event_process"]
    calibration_plans = tuple(
        generate_event_plan(
            source.coords_xy, len(source.native_background), source.sigma_m,
            float(base["pilot_matrix"]["amplitude_sigma"]), event, seed=seed,
        )
        for seed in FIT_SEEDS
    )
    cases: list[_Case] = []
    sequences: list[np.ndarray] = []
    for cell in fit["effective_cells"]:
        roster, coords, k, tree, static, _ = _cell_assets(
            source, base, task, cell, calibration_plans
        )
        for phase in PHASES:
            shifted = {**event, "first_start_step": int(event["first_start_step"]) + phase}
            for seed in FIT_SEEDS:
                plan = generate_event_plan(
                    source.coords_xy, len(source.native_background), source.sigma_m,
                    float(base["pilot_matrix"]["amplitude_sigma"]), shifted, seed=seed,
                )
                codes = _fit_codes(source, plan, roster)
                cases.append(_Case(
                    str(cell["density"]), str(cell["budget_id"]), phase, seed, plan,
                    roster, coords, k, tree, static, codes,
                ))
                sequences.append(codes)
    if len(cases) != fit["expected_cases"]:
        raise ValueError("censored fit case count changed")
    trigger = config["trigger"]
    models = (
        make_expiry_model(
            trigger_code=trigger["active_threshold_code"],
            delta_code=trigger["inherited_selected_delta_code"],
            maximum_silence_steps=trigger["maximum_silence_steps"],
        ),
        fit_conditional_mean_model(
            sequences,
            trigger_code=trigger["active_threshold_code"],
            delta_code=trigger["inherited_selected_delta_code"],
            maximum_silence_steps=trigger["maximum_silence_steps"],
        ),
    )
    rows: list[dict[str, Any]] = []
    for model in models:
        for case in cases:
            steps = len(case.codes) - 1
            static_actions = tuple(case.static for _ in range(steps))
            round_actions = tuple(
                tuple((step * case.k + offset) % len(case.roster) for offset in range(case.k))
                for step in range(steps)
            )
            static_loss = _evaluate(
                "static_fit", static_actions, static_actions, case.plan,
                source, case.roster, case.k,
            )["mean_loss"]
            round_loss = _evaluate(
                "round_robin", round_actions, round_actions, case.plan,
                source, case.roster, case.k,
            )["mean_loss"]
            reference_arm, reference_loss = min(
                (("static_fit", static_loss), ("round_robin", round_loss)),
                key=lambda row: (row[1], row[0]),
            )
            direct_actions = _ideal_tracker_actions(
                case.codes, case.coords, case.k, case.static,
                trigger["active_threshold_code"],
            )
            direct_loss = _evaluate(
                "direct_current_tracker", direct_actions, direct_actions,
                case.plan, source, case.roster, case.k,
            )["mean_loss"]
            result = run_censored_belief_protocol(
                case.codes, case.tree, case.coords, model,
                k=case.k, static=case.static, transport_config=base["transport"],
                loss_config=base["transport"]["profiles"]["no_loss"],
                seed=case.seed + int(base["transport"]["transport_seed_offset"]),
                simulate_always_announce=False,
            )
            evaluated = _evaluate(
                result.arm, result.requested_actions, result.realized_actions,
                case.plan, source, case.roster, case.k,
            )
            task_gain = _gain(reference_loss, evaluated["mean_loss"])
            direct_gain = _gain(reference_loss, direct_loss)
            totals = result.work["totals"]
            rows.append({
                "candidate": model.kind,
                "model_sha256": model.model_sha256,
                "density": case.density,
                "budget_id": case.budget_id,
                "phase_offset": case.phase,
                "event_seed": case.seed,
                "reference_arm": reference_arm,
                "reference_loss": reference_loss,
                "direct_loss": direct_loss,
                "candidate_loss": evaluated["mean_loss"],
                "active_target_steps": evaluated["active_target_steps"],
                "task_gain": task_gain,
                "direct_opportunity": direct_gain,
                "direct_gain_retained": task_gain / direct_gain if direct_gain > 0 else -1.0,
                "reporter_set_change_rate": (
                    result.reporter_set_changes / max(len(result.requested_actions), 1)
                ),
                "reporter_set_changes": result.reporter_set_changes,
                "frame_bytes": int(totals["tx_frame_bytes"]) + int(totals["rx_frame_bytes"]),
                "scheduled_receive_window_us": int(totals["scheduled_receive_window_us"]),
                "local_trigger_events": result.local_trigger_events,
                "action_sha256": result.action_sha256,
                "trigger_trace_sha256": result.trigger_trace_sha256,
                "belief_trace_sha256": result.belief_trace_sha256,
                "work": result.work,
            })
    summaries = [
        _summarize_candidate(name, rows, config["gate"]) for name in CANDIDATES
    ]
    passing = [row for row in summaries if row["passed"]]
    selected = min(
        passing,
        key=lambda row: (
            -min(phase["task_gain"] for phase in row["phase_rows"]),
            row["candidate_loss"], row["reporter_set_change_rate"], row["candidate"],
        ),
        default=None,
    )
    return {
        "schema": "autorole.spatial-event-censored-belief-fit-result.v1",
        "task_id": config["task_id"],
        "models": _model_rows(models),
        "fit_cases": len(cases),
        "candidate_rows": rows,
        "candidate_summaries": summaries,
        "selected_candidate": None if selected is None else selected["candidate"],
        "decision": (
            "REJECT_PER_NODE_CENSORED_BELIEF_RESEARCH_INTEGRAL_LOCAL_EVIDENCE"
            if selected is None
            else "OPEN_CONSUMED_VALIDATION_CENSORED_BELIEF_REPLAY"
        ),
        "native_validation_values_used": False,
        "validation_event_seeds_used": False,
        "test_partition_used": False,
        "boundaries": dict(config["boundaries"]),
    }


__all__ = [
    "CANDIDATES", "CELLS", "FIT_SEEDS", "PHASES", "run_censored_fit_diagnostic",
    "validate_censored_fit_config",
]

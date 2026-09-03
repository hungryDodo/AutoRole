"""Paired fit-only temporal-evidence communication-mechanism matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_censored_fit import CELLS, FIT_SEEDS, PHASES
from autorole.data.spatial_event_finite_hop import _evaluate
from autorole.data.spatial_event_protocols import one_byte_scores, run_protocol
from autorole.data.spatial_event_reporter_lease import _cell_assets, _validate_source
from autorole.data.spatial_event_task import PreparedSpatialSource, generate_event_plan
from autorole.data.spatial_event_temporal_evidence import (
    MODEL_DEFINITIONS,
    TemporalEvidenceModel,
    fit_temporal_evidence_models,
    run_temporal_transition_protocol,
    temporal_evidence_codes,
)
from autorole.data.spatial_event_temporal_summary_contract import (
    validate_temporal_summary_config,
)


@dataclass(frozen=True)
class _FitCase:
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
    sentinels: tuple[int, ...]
    observations: np.ndarray
    availability: np.ndarray
    raw_codes: np.ndarray


def _gain(reference: float, candidate: float) -> float:
    return (reference - candidate) / max(reference, 1e-12)


def _totals(work: Mapping[str, Any]) -> Mapping[str, int]:
    totals = work.get("totals")
    if not isinstance(totals, Mapping):
        raise ValueError("network work is missing its totals")
    return totals


def _frame_bytes(work: Mapping[str, Any]) -> int:
    totals = _totals(work)
    return int(totals["tx_frame_bytes"]) + int(totals["rx_frame_bytes"])


def _actual_listen(work: Mapping[str, Any]) -> int:
    return int(_totals(work)["scheduled_receive_window_us"])


def _potential_listen(case: _FitCase, steps: int, cadence: int, window_us: int) -> int:
    return len(range(0, steps, cadence)) * sum(case.tree.depth) * window_us


def _change_metrics(
    actions: tuple[tuple[int, ...], ...], k: int,
) -> tuple[float, float]:
    transitions = tuple(zip(actions[:-1], actions[1:], strict=True))
    changes = sum(left != right for left, right in transitions)
    turnover = [1.0 - len(set(left) & set(right)) / k for left, right in transitions]
    return changes / max(len(actions), 1), float(np.mean(turnover)) if turnover else 0.0


def _parent_row_map(
    parent: Mapping[str, Any], config: Mapping[str, Any],
) -> dict[tuple[str, str, str, int, int], Mapping[str, Any]]:
    if (
        parent.get("schema") != "autorole.spatial-event-temporal-evidence-fit-result.v1"
        or parent.get("task_id") != "freiburg-moving-event-temporal-evidence-fit-v1"
        or parent.get("decision") != config["parents"]["temporal_result"]["decision"]
        or parent.get("native_validation_values_used") is not False
        or parent.get("validation_event_seeds_used") is not False
        or parent.get("test_partition_used") is not False
    ):
        raise ValueError("parent temporal result boundary changed")
    rows = parent.get("candidate_rows")
    if not isinstance(rows, list) or len(rows) != 432:
        raise ValueError("parent temporal result lacks its complete candidate roster")
    mapped: dict[tuple[str, str, str, int, int], Mapping[str, Any]] = {}
    mechanisms = {str(row["id"]) for row in config["temporal_mechanisms"]["variants"]}
    numeric = (
        "reference_loss", "fast_teacher_loss", "dwell_teacher_loss", "paid_loss",
        "fast_teacher_gain", "dwell_teacher_gain", "paid_task_gain",
        "strong_cadence8_loss",
    )
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("parent temporal row must be a mapping")
        key = (
            str(row.get("mechanism")), str(row.get("density")),
            str(row.get("budget_id")), int(row.get("phase_offset", -1)),
            int(row.get("event_seed", -1)),
        )
        if (
            key in mapped or key[0] not in mechanisms or key[3] not in PHASES
            or key[4] not in FIT_SEEDS
            or any(not np.isfinite(float(row.get(name, np.nan))) for name in numeric)
        ):
            raise ValueError("parent temporal row identity or metric changed")
        mapped[key] = row
    if len(mapped) != 432:
        raise ValueError("parent temporal rows are incomplete or duplicated")
    return mapped


def _build_cases(
    source: PreparedSpatialSource, config: Mapping[str, Any],
    base: Mapping[str, Any], task: Mapping[str, Any],
) -> tuple[list[_FitCase], dict[tuple[str, str], tuple[TemporalEvidenceModel, ...]]]:
    event = task["event_process"]
    calibration_plans = tuple(
        generate_event_plan(
            source.coords_xy, len(source.native_background), source.sigma_m,
            float(base["pilot_matrix"]["amplitude_sigma"]), event, seed=seed,
        ) for seed in FIT_SEEDS
    )
    cases: list[_FitCase] = []
    models_by_cell: dict[tuple[str, str], tuple[TemporalEvidenceModel, ...]] = {}
    for cell in config["fit_matrix"]["effective_cells"]:
        roster, coords, k, tree, static, sentinels = _cell_assets(
            source, base, task, cell, calibration_plans
        )
        availability = source.availability[:, roster]
        key = (str(cell["density"]), str(cell["budget_id"]))
        models_by_cell[key] = fit_temporal_evidence_models(
            source.resampled_background[:, roster], availability
        )
        for phase in PHASES:
            shifted = {**event, "first_start_step": int(event["first_start_step"]) + phase}
            for seed in FIT_SEEDS:
                plan = generate_event_plan(
                    source.coords_xy, len(source.native_background), source.sigma_m,
                    float(base["pilot_matrix"]["amplitude_sigma"]), shifted, seed=seed,
                )
                observations = source.resampled_background[:, roster] + plan.signal[:, roster]
                cases.append(_FitCase(
                    key[0], key[1], phase, seed, plan, roster, coords, k, tree,
                    static, sentinels, observations, availability,
                    one_byte_scores(observations, availability),
                ))
    if len(cases) != config["fit_matrix"]["expected_cases"]:
        raise ValueError("temporal summary fit case count changed")
    return cases, models_by_cell


def _reference_rows(
    case: _FitCase, source: PreparedSpatialSource, base: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    steps = len(case.raw_codes) - 1
    static_actions = tuple(case.static for _ in range(steps))
    round_actions = tuple(
        tuple((step * case.k + offset) % len(case.roster) for offset in range(case.k))
        for step in range(steps)
    )
    static_controls = []
    for name, actions in (("static_fit", static_actions), ("round_robin", round_actions)):
        result = _evaluate(
            name, actions, actions, case.plan, source, case.roster, case.k
        )
        static_controls.append((name, result))
    static_name, static_eval = min(
        static_controls, key=lambda row: (row[1]["mean_loss"], row[0])
    )
    raw_controls = []
    for arm in ("spatial_moment_tree", "exact_tree_topk"):
        result = run_protocol(
            arm, case.raw_codes, case.tree, case.coords, k=case.k,
            static=case.static, sentinels=case.sentinels, trigger_code=51,
            transport_config=base["transport"],
            loss_config=base["transport"]["profiles"]["no_loss"],
            seed=case.seed + int(base["transport"]["transport_seed_offset"]), cadence=8,
        )
        evaluated = _evaluate(
            f"raw_cadence8_{arm}", result.requested_actions, result.realized_actions,
            case.plan, source, case.roster, case.k,
        )
        raw_controls.append((arm, evaluated, result))
    raw_name, raw_eval, raw_result = min(
        raw_controls, key=lambda row: (row[1]["mean_loss"], row[0])
    )
    raw_change, raw_turnover = _change_metrics(raw_result.requested_actions, case.k)
    window_us = int(base["transport"]["scheduled_receive_window_us"])
    return (
        {"arm": static_name, "loss": float(static_eval["mean_loss"])},
        {
            "arm": raw_name, "loss": float(raw_eval["mean_loss"]),
            "work": raw_result.work, "frame_bytes": _frame_bytes(raw_result.work),
            "actual_listen_us": _actual_listen(raw_result.work),
            "potential_listen_us": _potential_listen(case, steps, 8, window_us),
            "reporter_set_change_rate": raw_change,
            "element_turnover_rate": raw_turnover,
            "active_step_element_turnover_rate": float(raw_eval["action_change_rate"]),
            "active_target_steps": int(raw_eval["active_target_steps"]),
            "low_rate_sensing_requests": steps * case.tree.node_count,
            "low_rate_sensing_realized": int(np.count_nonzero(case.raw_codes[:-1] != 255)),
            "protocol_operation_proxy": (
                raw_result.integer_adds + raw_result.integer_multiplies
                + raw_result.integer_compares
            ),
        },
    )


def _run_candidate(
    protocol: Mapping[str, Any], codes: np.ndarray, model: TemporalEvidenceModel,
    case: _FitCase, source: PreparedSpatialSource, base: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    cadence = int(config["parallel_protocols"]["cadence_steps"])
    seed = case.seed + int(base["transport"]["transport_seed_offset"])
    implementation = str(protocol["implementation"])
    if implementation in ("spatial_moment_tree", "exact_tree_topk"):
        result = run_protocol(
            implementation, codes, case.tree, case.coords, k=case.k,
            static=case.static, sentinels=case.sentinels, trigger_code=51,
            transport_config=base["transport"],
            loss_config=base["transport"]["profiles"]["no_loss"],
            seed=seed, cadence=cadence,
        )
        requested, realized, work = result.requested_actions, result.realized_actions, result.work
        operations = {
            "integer_adds": result.integer_adds, "integer_multiplies": result.integer_multiplies,
            "integer_compares": result.integer_compares,
            "temporal_filter_operation_proxy": int(np.count_nonzero(codes[:-1] != 255))
            * {"fir_mean": 3, "ewma": 4, "two_sided_cusum": 6}[model.kind],
        }
        transition = None
    else:
        spec = config["parallel_protocols"]["batched_transition"]
        result = run_temporal_transition_protocol(
            codes, case.tree, case.coords, model, k=case.k, static=case.static,
            trigger_code=int(spec["trigger_code"]), delta_code=int(spec["active_delta_code"]),
            maximum_refresh_steps=int(spec["maximum_active_refresh_steps"]),
            minimum_dwell_steps=int(spec["minimum_dwell_steps"]),
            transport_config=base["transport"],
            loss_config=base["transport"]["profiles"]["no_loss"], seed=seed, cadence=cadence,
        )
        requested = realized = result.actions.actions
        work = result.work
        operations = {
            "integer_adds": 0, "integer_multiplies": 0,
            "integer_compares": len(requested) * case.tree.node_count,
            "temporal_filter_operation_proxy": result.local_filter_operation_proxy,
        }
        transition = {
            "activation_messages": result.activation_messages,
            "deactivation_messages": result.deactivation_messages,
            "delta_messages": result.delta_messages, "refresh_messages": result.refresh_messages,
            "local_update_deliveries": result.local_update_deliveries,
        }
    evaluated = _evaluate(
        f"{model.name}_{protocol['id']}", requested, realized,
        case.plan, source, case.roster, case.k,
    )
    steps = len(codes) - 1
    change_rate, turnover_rate = _change_metrics(requested, case.k)
    window_us = int(base["transport"]["scheduled_receive_window_us"])
    return {
        "loss": float(evaluated["mean_loss"]),
        "reporter_set_change_rate": change_rate,
        "element_turnover_rate": turnover_rate,
        "active_step_element_turnover_rate": float(evaluated["action_change_rate"]),
        "active_target_steps": int(evaluated["active_target_steps"]),
        "actions_requested": sum(len(row) for row in requested),
        "actions_realized": sum(len(row) for row in realized),
        "work": work, "frame_bytes": _frame_bytes(work),
        "actual_listen_us": _actual_listen(work),
        "potential_listen_us": _potential_listen(case, steps, cadence, window_us),
        "low_rate_sensing_requests": steps * case.tree.node_count,
        "low_rate_sensing_realized": int(np.count_nonzero(codes[:-1] != 255)),
        "operations": operations, "transition": transition,
    }


def _summarize_pair(
    pair_id: str, rows: list[dict[str, Any]], gate: Mapping[str, Any],
) -> dict[str, Any]:
    selected = [row for row in rows if row["pair_id"] == pair_id]
    metrics = (
        "task_gain_vs_raw_cadence8", "task_gain_vs_static", "task_loss",
        "fast_teacher_loss", "dwell_teacher_loss", "parent_per_step_paid_loss",
        "candidate_reporter_set_change_rate", "raw_reporter_set_change_rate",
        "candidate_element_turnover_rate", "raw_element_turnover_rate",
        "candidate_active_step_element_turnover_rate",
        "raw_active_step_element_turnover_rate",
        "sensing_request_difference", "sensing_realized_difference",
        "temporal_filter_operations_per_realized_sample",
        "candidate_protocol_operation_proxy", "raw_protocol_operation_proxy",
        "candidate_frame_bytes", "raw_frame_bytes", "frame_byte_reduction",
        "candidate_actual_listen_us", "raw_actual_listen_us", "actual_listen_reduction",
        "candidate_potential_listen_us", "raw_potential_listen_us",
        "potential_listen_reduction", "teacher_to_candidate_loss_increase",
        "dwell_to_candidate_loss_increase",
    )
    phase_rows = []
    for phase in PHASES:
        local = [row for row in selected if row["phase_offset"] == phase]
        if len(local) != len(FIT_SEEDS) * len(CELLS):
            raise ValueError("temporal summary pair lacks a complete phase matrix")
        means = {name: float(np.mean([row[name] for row in local])) for name in metrics}
        task = bool(
            means["task_gain_vs_raw_cadence8"]
            >= gate["minimum_phase_mean_task_gain_vs_raw_cadence8"]
            and means["candidate_reporter_set_change_rate"]
            <= gate["maximum_reporter_set_change_rate"]
        )
        work = bool(
            means["sensing_request_difference"] == 0.0
            and means["sensing_realized_difference"] == 0.0
            and means["temporal_filter_operations_per_realized_sample"]
            <= gate["maximum_temporal_filter_operation_proxy_per_realized_sample"]
            and means["frame_byte_reduction"]
            >= gate["minimum_tx_plus_rx_frame_byte_reduction_vs_raw_cadence8"]
            and means["actual_listen_reduction"]
            >= gate["minimum_actual_scheduled_receive_reduction_vs_raw_cadence8"]
            and means["potential_listen_reduction"]
            >= gate["minimum_potential_receive_slot_reduction_vs_raw_cadence8"]
        )
        phase_rows.append({"phase_offset": phase, **means, "task_passed": task,
                           "work_passed": work, "system_passed": task and work})
    cell_rows = []
    for density, budget, _ in CELLS:
        local = [row for row in selected if row["density"] == density
                 and row["budget_id"] == budget]
        if len(local) != len(FIT_SEEDS) * len(PHASES):
            raise ValueError("temporal summary pair lacks a complete cell matrix")
        gain = float(np.mean([row["task_gain_vs_raw_cadence8"] for row in local]))
        cell_rows.append({"density": density, "budget_id": budget, "mean_task_gain": gain,
                          "task_passed": gain >= gate["minimum_cell_mean_task_gain_vs_raw_cadence8"]})
    means = {name: float(np.mean([row[name] for row in selected])) for name in metrics}
    task_phases = sum(row["task_passed"] for row in phase_rows)
    system_phases = sum(row["system_passed"] for row in phase_rows)
    task_cells = sum(row["task_passed"] for row in cell_rows)
    task_passed = bool(
        means["task_gain_vs_raw_cadence8"] >= gate["minimum_mean_task_gain_vs_raw_cadence8"]
        and means["candidate_reporter_set_change_rate"]
        <= gate["maximum_reporter_set_change_rate"]
        and task_phases >= gate["minimum_passing_phases"]
        and task_cells >= gate["minimum_passing_cells"]
    )
    work_passed = bool(
        means["sensing_request_difference"] == 0.0
        and means["sensing_realized_difference"] == 0.0
        and means["temporal_filter_operations_per_realized_sample"]
        <= gate["maximum_temporal_filter_operation_proxy_per_realized_sample"]
        and means["frame_byte_reduction"]
        >= gate["minimum_tx_plus_rx_frame_byte_reduction_vs_raw_cadence8"]
        and means["actual_listen_reduction"]
        >= gate["minimum_actual_scheduled_receive_reduction_vs_raw_cadence8"]
        and means["potential_listen_reduction"]
        >= gate["minimum_potential_receive_slot_reduction_vs_raw_cadence8"]
    )
    return {
        "pair_id": pair_id, **means, "phase_rows": phase_rows, "cell_rows": cell_rows,
        "passing_task_phases": task_phases, "passing_system_phases": system_phases,
        "passing_task_cells": task_cells, "task_passed": task_passed,
        "work_passed": work_passed,
        "system_passed": bool(task_passed and work_passed
                              and system_phases >= gate["minimum_passing_phases"]),
    }


def run_temporal_summary_fit_matrix(
    source: PreparedSpatialSource, config: Mapping[str, Any], base: Mapping[str, Any],
    task: Mapping[str, Any], parent: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_temporal_summary_config(config)
    _validate_source(source)
    parent_rows = _parent_row_map(parent, config)
    cases, models_by_cell = _build_cases(source, config, base, task)
    parent_models = parent.get("model_rows")
    if not isinstance(parent_models, Mapping):
        raise ValueError("parent temporal result lacks fitted model identities")
    for key, models in models_by_cell.items():
        if [model.summary() for model in models] != parent_models.get(f"{key[0]}:{key[1]}"):
            raise ValueError("refitted temporal model differs from parent calibration")
    rows, controls = [], []
    for case in cases:
        static, raw = _reference_rows(case, source, base)
        controls.append({
            "density": case.density, "budget_id": case.budget_id,
            "phase_offset": case.phase, "event_seed": case.seed,
            "static_reference": static, "raw_cadence8_reference": raw,
        })
        for model in models_by_cell[(case.density, case.budget_id)]:
            key = (model.name, case.density, case.budget_id, case.phase, case.seed)
            earlier = parent_rows[key]
            if (
                earlier.get("model_sha256") != model.model_sha256
                or float(earlier["reference_loss"]) != static["loss"]
                or float(earlier["strong_cadence8_loss"]) != raw["loss"]
                or earlier.get("strong_cadence8_arm") != raw["arm"]
            ):
                raise ValueError("parent and rework cases are not exactly paired")
            codes = temporal_evidence_codes(case.observations, case.availability, model)
            for protocol in config["parallel_protocols"]["variants"]:
                candidate = _run_candidate(protocol, codes, model, case, source, base, config)
                pair_id = f"{model.name}:{protocol['id']}"
                rows.append({
                    "pair_id": pair_id, "mechanism": model.name,
                    "protocol": protocol["id"], "model_sha256": model.model_sha256,
                    "density": case.density, "budget_id": case.budget_id,
                    "phase_offset": case.phase, "event_seed": case.seed,
                    "static_reference_arm": static["arm"], "static_reference_loss": static["loss"],
                    "raw_cadence8_reference_arm": raw["arm"],
                    "raw_cadence8_reference_loss": raw["loss"],
                    "task_loss": candidate["loss"],
                    "task_gain_vs_raw_cadence8": _gain(raw["loss"], candidate["loss"]),
                    "task_gain_vs_static": _gain(static["loss"], candidate["loss"]),
                    "fast_teacher_loss": float(earlier["fast_teacher_loss"]),
                    "dwell_teacher_loss": float(earlier["dwell_teacher_loss"]),
                    "parent_per_step_paid_loss": float(earlier["paid_loss"]),
                    "teacher_to_candidate_loss_increase": (
                        candidate["loss"] - float(earlier["fast_teacher_loss"])
                    ) / max(float(earlier["fast_teacher_loss"]), 1e-12),
                    "dwell_to_candidate_loss_increase": (
                        candidate["loss"] - float(earlier["dwell_teacher_loss"])
                    ) / max(float(earlier["dwell_teacher_loss"]), 1e-12),
                    "candidate_reporter_set_change_rate": candidate["reporter_set_change_rate"],
                    "raw_reporter_set_change_rate": raw["reporter_set_change_rate"],
                    "candidate_element_turnover_rate": candidate["element_turnover_rate"],
                    "raw_element_turnover_rate": raw["element_turnover_rate"],
                    "candidate_active_step_element_turnover_rate": (
                        candidate["active_step_element_turnover_rate"]
                    ),
                    "raw_active_step_element_turnover_rate": (
                        raw["active_step_element_turnover_rate"]
                    ),
                    "sensing_request_difference": (
                        candidate["low_rate_sensing_requests"]
                        - raw["low_rate_sensing_requests"]
                    ),
                    "sensing_realized_difference": (
                        candidate["low_rate_sensing_realized"]
                        - raw["low_rate_sensing_realized"]
                    ),
                    "temporal_filter_operations_per_realized_sample": (
                        candidate["operations"]["temporal_filter_operation_proxy"]
                        / max(candidate["low_rate_sensing_realized"], 1)
                    ),
                    "candidate_protocol_operation_proxy": sum(
                        candidate["operations"][name]
                        for name in ("integer_adds", "integer_multiplies", "integer_compares")
                    ),
                    "raw_protocol_operation_proxy": raw["protocol_operation_proxy"],
                    "active_target_steps": candidate["active_target_steps"],
                    "candidate_frame_bytes": candidate["frame_bytes"],
                    "raw_frame_bytes": raw["frame_bytes"],
                    "frame_byte_reduction": 1.0 - candidate["frame_bytes"] / max(raw["frame_bytes"], 1),
                    "candidate_actual_listen_us": candidate["actual_listen_us"],
                    "raw_actual_listen_us": raw["actual_listen_us"],
                    "actual_listen_reduction": 1.0 - candidate["actual_listen_us"] / max(raw["actual_listen_us"], 1),
                    "candidate_potential_listen_us": candidate["potential_listen_us"],
                    "raw_potential_listen_us": raw["potential_listen_us"],
                    "potential_listen_reduction": 1.0 - candidate["potential_listen_us"] / max(raw["potential_listen_us"], 1),
                    "low_rate_sensing_requests": candidate["low_rate_sensing_requests"],
                    "low_rate_sensing_realized": candidate["low_rate_sensing_realized"],
                    "operations": candidate["operations"], "transition": candidate["transition"],
                    "candidate_work": candidate["work"], "raw_reference_work": raw["work"],
                })
    if len(rows) != config["fit_matrix"]["expected_candidate_rows"]:
        raise ValueError("temporal summary candidate denominator changed")
    pair_ids = sorted({row["pair_id"] for row in rows})
    summaries = [_summarize_pair(pair_id, rows, config["gate"]) for pair_id in pair_ids]
    task_candidates = [row for row in summaries if row["task_passed"]]
    system_candidates = [row for row in summaries if row["system_passed"]]
    def select(values: list[dict[str, Any]]) -> dict[str, Any] | None:
        return min(values, key=lambda row: (
            -min(phase["task_gain_vs_raw_cadence8"] for phase in row["phase_rows"]),
            -row["task_gain_vs_raw_cadence8"],
            -min(cell["mean_task_gain"] for cell in row["cell_rows"]),
            -row["frame_byte_reduction"], -row["actual_listen_reduction"], row["pair_id"],
        ), default=None)
    selected_task, selected_system = select(task_candidates), select(system_candidates)
    teacher_headroom = float(np.mean([
        _gain(float(row["strong_cadence8_loss"]), float(row["fast_teacher_loss"]))
        for row in parent_rows.values()
    ]))
    if selected_system is not None:
        decision = "OPEN_CONSUMED_VALIDATION_TEMPORAL_SUMMARY_WITHOUT_REFIT"
    elif selected_task is not None:
        decision = "TEMPORAL_SUMMARY_TASK_PASS_WORK_FAIL_RESEARCH_LOWER_DUTY_CYCLE"
    elif teacher_headroom >= 0.15:
        decision = "TEMPORAL_TEACHER_PASS_SUMMARIES_FAIL_ATTRIBUTE_CADENCE_OR_COMPRESSION"
    else:
        decision = "CLOSE_FREIBURG_SYNTHETIC_OVERLAY_PIVOT_REAL_EVENT_ROUTE"
    return {
        "schema": "autorole.spatial-event-temporal-summary-fit-result.v1",
        "task_id": config["task_id"], "fit_cases": len(cases),
        "candidate_rows": rows, "candidate_summaries": summaries,
        "control_rows": controls, "candidate_pair_count": len(pair_ids),
        "temporal_teacher_headroom_vs_raw_cadence8": teacher_headroom,
        "selected_task_candidate": None if selected_task is None else selected_task["pair_id"],
        "selected_system_candidate": None if selected_system is None else selected_system["pair_id"],
        "decision": decision, "native_validation_values_used": False,
        "validation_event_seeds_used": False, "test_partition_used": False,
        "boundaries": dict(config["boundaries"]),
    }


__all__ = ["run_temporal_summary_fit_matrix", "_summarize_pair"]

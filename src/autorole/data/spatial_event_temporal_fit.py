"""Paired fit-only root-cause matrix for Freiburg temporal event evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_censored_fit import CELLS, FIT_SEEDS, PHASES
from autorole.data.spatial_event_finite_hop import _evaluate, _ideal_tracker_actions
from autorole.data.spatial_event_protocols import one_byte_scores, run_protocol
from autorole.data.spatial_event_reporter_lease import _cell_assets, _validate_source
from autorole.data.spatial_event_task import PreparedSpatialSource, generate_event_plan
from autorole.data.spatial_event_temporal_evidence import (
    MODEL_DEFINITIONS,
    TemporalEvidenceModel,
    fit_temporal_evidence_models,
    run_temporal_transition_protocol,
    temporal_evidence_codes,
    temporal_teacher_actions,
)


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


def validate_temporal_fit_config(config: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(config)
    required = (
        "parents", "fit_matrix", "mechanisms", "background_calibration",
        "information_cut", "selector", "paid_transition_protocol", "root_cause_metrics",
        "references", "gate", "work", "boundaries",
    )
    if (
        value.get("schema") != "autorole.spatial-event-temporal-evidence-fit-matrix.v1"
        or value.get("task_id") != "freiburg-moving-event-temporal-evidence-fit-v1"
        or any(not isinstance(value.get(name), Mapping) for name in required if name != "root_cause_metrics")
        or not isinstance(value.get("root_cause_metrics"), list)
    ):
        raise ValueError("temporal fit schema, task, or section roster changed")
    expected_parents = {
        "censored_config": (
            "configs/tasks/spatial_event_censored_belief_fit_diagnostic.yaml",
            "618eecfaf38a3301d588c13d3e7225df13a7a4dbac9c0a088ed770b48f51c037",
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
        row = value["parents"].get(name)
        if not isinstance(row, Mapping) or row.get("path") != path or row.get("sha256") != digest:
            raise ValueError("temporal fit parent config identity changed")
    result = value["parents"].get("censored_result")
    if not isinstance(result, Mapping) or dict(result) != {
        "path": "outputs/p1r_spatial/spatial_event_censored_belief_fit_diagnostic_v1.json",
        "sha256": "ae5768719f5d420b40eb11f5bd77ca7a3b556a811d05223e17c2c9a9fb327941",
        "evidence_id": "autorole-p1r-spatial-event-censored-belief-fit-v1-20260903",
        "decision": "REJECT_PER_NODE_CENSORED_BELIEF_RESEARCH_INTEGRAL_LOCAL_EVIDENCE",
    }:
        raise ValueError("temporal fit parent result identity changed")
    fit = value["fit_matrix"]
    if (
        tuple(fit.get("event_seeds", ())) != FIT_SEEDS
        or tuple(fit.get("phase_offsets", ())) != PHASES
        or _cells(fit.get("effective_cells")) != CELLS
        or fit.get("expected_cases") != 72
        or fit.get("background") != "train_resampled_innovation_only"
        or fit.get("availability") != "native_validation_mask_without_native_values"
        or fit.get("prototype_observed_before_freeze") is not True
        or fit.get("prototype_role") != "exploratory_mechanism_ranking_not_independent_evidence"
        or fit.get("every_variant_and_case_retained") is not True
    ):
        raise ValueError("temporal fit matrix or exploratory boundary changed")
    mechanisms = value["mechanisms"]
    variants = tuple(
        {"name": row.pop("id"), **row}
        for original in mechanisms.get("variants", ())
        for row in [dict(original)]
    )
    if (
        variants != MODEL_DEFINITIONS
        or mechanisms.get("parameter_rationale") != {
            "memory_steps": [4, 8], "event_duration_steps": 16,
            "memory_is_quarter_or_half_event_duration": True,
            "cusum_drifts_in_train_standardized_innovation_units": [0.5, 1.0],
        }
        or mechanisms.get("no_additional_parameter_search_after_matrix") is not True
    ):
        raise ValueError("temporal fit mechanism roster changed")
    if value["background_calibration"] != {
        "source": "train_resampled_background_only",
        "statistic_center": "per_node_median", "upper_quantile": 0.95,
        "upper_quantile_target_score": 2.0, "minimum_scale": 0.1,
        "output_score_range": [0.0, 10.0], "output_code_range": [0, 254],
        "unavailable_code": 255, "fit_and_application_reset_at_split_start": True,
    }:
        raise ValueError("temporal evidence calibration changed")
    info = value["information_cut"]
    if (
        info.get("decision") != "choose_rich_reporters_for_target_step_t_plus_1"
        or info.get("local_state")
        != "current_and_past_own_available_signed_standardized_innovation_only"
        or info.get("global_teacher_input") != "same_cut_union_of_local_temporal_scores"
        or info.get("paid_sink_input")
        != "delivered_explicit_state_transition_or_prior_delivered_state"
        or tuple(info.get("forbidden", ())) != (
            "native_validation_value", "validation_event_seed", "target_step_event_signal",
            "current_or_future_event_center", "future_background", "sealed_test_value",
            "hidden_transport_outcome",
        )
        or info.get("global_teacher_admission_eligible") is not False
        or info.get("paid_protocol_admission_eligible") is not True
    ):
        raise ValueError("temporal fit information cut changed")
    selector = value["selector"]
    if selector != {
        "spatial_decoder": "score_weighted_native_coordinate_centroid_plus_causal_velocity",
        "evidence_threshold_score": 2.0, "evidence_threshold_code": 51,
        "fast_teacher_minimum_dwell_steps": 1,
        "persistent_teacher_and_paid_minimum_dwell_steps": 4,
        "dwell_rationale": "quarter_of_sixteen_step_event_duration",
    }:
        raise ValueError("temporal fit selector changed")
    protocol = value["paid_transition_protocol"]
    if (
        protocol.get("loss_profile") != "no_loss"
        or protocol.get("local_messages") != {
            "activation": "current_temporal_score_code", "deactivation": "explicit_zero_code",
            "active_delta_code": 64, "maximum_active_refresh_steps": 8,
            "payload_bytes": 1,
        }
        or protocol.get("sink_state") != "last_successfully_delivered_explicit_state"
        or protocol.get("assignment")
        != "changed_nodes_receive_explicit_activate_or_deactivate_unicast"
        or protocol.get("possible_source_slot_each_node_each_step") is not True
        or protocol.get("silent_source_receive_window_charged_on_every_path_hop") is not True
        or protocol.get("ambiguous_loss_or_unscheduled_silence_rejected") is not True
    ):
        raise ValueError("temporal transition protocol changed")
    gate = value["gate"]
    numeric = {
        "minimum_fast_teacher_opportunity": 0.15,
        "minimum_paid_task_gain_vs_static_round_reference": 0.10,
        "minimum_paid_gain_vs_strong_cadence8_reference": 0.05,
        "minimum_paid_gain_retained_vs_matched_dwell_teacher": 0.80,
        "maximum_paid_reporter_set_change_rate": 0.25,
        "minimum_passing_phases": 7,
        "phase_count": 8,
        "system_minimum_tx_plus_rx_frame_byte_reduction_vs_strong_cadence8": 0.0,
        "system_minimum_potential_slot_listen_reduction_vs_cadence8": 0.0,
    }
    if (
        any(float(gate.get(name, -1)) != expected for name, expected in numeric.items())
        or gate.get("require_every_seed_and_cell") is not True
        or gate.get("selection_rule") != (
            "Among task-passing mechanisms, maximize minimum phase paid task gain, then mean paid "
            "task gain, mean gain retention, negative frame bytes, and mechanism id."
        )
        or tuple(gate.get(name) for name in (
            "if_task_and_system_pass", "if_task_passes_system_fails",
            "if_teacher_passes_paid_fails", "if_all_teachers_fail",
        )) != (
            "open_consumed_validation_temporal_evidence",
            "retain_task_insight_and_rework_distributed_summary_on_fit",
            "isolate_local_trigger_and_control_plane_loss",
            "close_freiburg_synthetic_overlay_and_pivot_real_event_route",
        )
    ):
        raise ValueError("temporal fit gate changed")
    if value["references"] != {
        "task": "lower_loss_whole_arm_of_static_fit_and_round_robin",
        "fast_diagnostic": "original_raw_current_global_tracker",
        "system": "lower_task_loss_whole_arm_of_cadence8_moment_and_cadence8_exact_topk",
        "system_reference_task_and_work_never_mixed_across_arms": True,
    }:
        raise ValueError("temporal fit reference roster changed")
    expected_metrics = (
        "raw_current_task_opportunity", "filtered_fast_teacher_opportunity",
        "four_step_dwell_task_loss", "paid_transition_task_loss",
        "gain_retained_from_matched_dwell_teacher", "background_false_activation_rate",
        "event_region_score_gap", "background_lag_one_correlation",
        "reporter_set_change_incidence", "element_turnover_rate",
        "mean_reporter_dwell_steps", "activation_deactivation_delta_and_refresh_messages",
        "tx_rx_frame_bytes_and_potential_slot_listen_us",
        "per_phase_per_seed_per_cell_full_denominators",
    )
    expected_work = (
        "low_rate_sensing_requests_and_realized", "local_filter_operation_proxy",
        "origin_and_relay_payload_bytes", "tx_and_rx_frame_bytes", "tx_and_rx_airtime_us",
        "scheduled_silence_receive_window_us", "potential_slot_listen_us",
        "activation_deactivation_delta_and_refresh_counts", "assignment_frame_work",
    )
    if (
        tuple(value["root_cause_metrics"]) != expected_metrics
        or tuple(value["work"].get("report_separately", ())) != expected_work
        or value["work"].get("never_sum_logical_and_physical_work") is not True
        or value["work"].get("never_call_modeled_work_energy") is not True
    ):
        raise ValueError("temporal fit root-cause or work schema changed")
    boundaries = value["boundaries"]
    true_fields = (
        "development_only", "fit_only", "post_fit_exploratory_design",
        "synthetic_event_truth", "native_coordinates_and_availability_mask",
    )
    false_fields = (
        "native_validation_values_used", "validation_event_seeds_used", "test_partition_used",
        "native_event_claim", "measured_radio_or_energy", "learner_or_simulator_used",
        "role_necessity_claim", "firmware_or_hardware_used",
    )
    if (
        any(boundaries.get(name) is not True for name in true_fields)
        or any(boundaries.get(name) is not False for name in false_fields)
        or value.get("output_json")
        != "outputs/p1r_spatial/spatial_event_temporal_evidence_fit_matrix_v1.json"
    ):
        raise ValueError("temporal fit claim boundary or output changed")
    return value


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


def _total_frame_bytes(work: Mapping[str, object]) -> int:
    totals = work["totals"]  # type: ignore[index]
    return int(totals["tx_frame_bytes"]) + int(totals["rx_frame_bytes"])  # type: ignore[index]


def _score_diagnostics(
    codes: np.ndarray, availability: np.ndarray, coords: np.ndarray, plan: object,
    background_codes: np.ndarray,
) -> dict[str, float]:
    values = np.where(codes == 255, np.nan, codes.astype(np.float64) * (10.0 / 254.0))
    background = np.where(
        background_codes == 255, np.nan,
        background_codes.astype(np.float64) * (10.0 / 254.0),
    )
    pair = availability[1:] & availability[:-1]
    left, right = background[1:][pair], background[:-1][pair]
    lag_one = (
        float(np.corrcoef(left, right)[0, 1])
        if len(left) > 2 and float(np.std(left)) > 0.0 and float(np.std(right)) > 0.0 else 0.0
    )
    inside, outside = [], []
    for step in np.flatnonzero(plan.active):  # type: ignore[attr-defined]
        distance = np.linalg.norm(coords - plan.centers_xy[step], axis=1)  # type: ignore[attr-defined]
        inside.extend(values[step][(distance <= plan.sigma_m) & availability[step]].tolist())  # type: ignore[attr-defined]
        outside.extend(values[step][(distance >= 2.0 * plan.sigma_m) & availability[step]].tolist())  # type: ignore[attr-defined]
    if not inside or not outside:
        raise ValueError("temporal score diagnostic lacks an event-region denominator")
    return {
        "background_false_activation_rate": float(np.mean(background[availability] > 2.0)),
        "background_lag_one_correlation": lag_one,
        "event_region_score_gap": float(np.nanmean(inside) - np.nanmean(outside)),
        "event_region_inside_count": len(inside),
        "event_region_outside_count": len(outside),
    }


def _summarize(
    name: str, rows: list[dict[str, Any]], gate: Mapping[str, Any],
) -> dict[str, Any]:
    metrics = (
        "fast_teacher_gain", "dwell_teacher_gain", "paid_task_gain",
        "paid_gain_vs_strong_cadence8", "paid_gain_retained_vs_dwell_teacher",
        "paid_reporter_set_change_rate", "paid_element_turnover_rate",
        "background_false_activation_rate", "background_lag_one_correlation",
        "event_region_score_gap", "paid_frame_bytes", "strong_cadence8_frame_bytes",
        "frame_byte_reduction_vs_strong_cadence8", "paid_potential_slot_listen_us",
        "cadence8_potential_slot_listen_us", "potential_slot_listen_reduction_vs_cadence8",
    )
    phase_rows = []
    for phase in PHASES:
        local = [row for row in rows if row["mechanism"] == name and row["phase_offset"] == phase]
        if len(local) != len(FIT_SEEDS) * len(CELLS):
            raise ValueError("temporal mechanism lacks a complete phase matrix")
        means = {field: float(np.mean([row[field] for row in local])) for field in metrics}
        task_passed = bool(
            means["fast_teacher_gain"] >= gate["minimum_fast_teacher_opportunity"]
            and means["paid_task_gain"]
            >= gate["minimum_paid_task_gain_vs_static_round_reference"]
            and means["paid_gain_vs_strong_cadence8"]
            >= gate["minimum_paid_gain_vs_strong_cadence8_reference"]
            and means["paid_gain_retained_vs_dwell_teacher"]
            >= gate["minimum_paid_gain_retained_vs_matched_dwell_teacher"]
            and means["paid_reporter_set_change_rate"]
            <= gate["maximum_paid_reporter_set_change_rate"]
        )
        system_passed = bool(
            task_passed
            and means["frame_byte_reduction_vs_strong_cadence8"]
            >= gate["system_minimum_tx_plus_rx_frame_byte_reduction_vs_strong_cadence8"]
            and means["potential_slot_listen_reduction_vs_cadence8"]
            >= gate["system_minimum_potential_slot_listen_reduction_vs_cadence8"]
        )
        phase_rows.append({"phase_offset": phase, **means, "task_passed": task_passed,
                           "system_passed": system_passed})
    means = {field: float(np.mean([row[field] for row in phase_rows])) for field in metrics}
    task_phases = sum(row["task_passed"] for row in phase_rows)
    system_phases = sum(row["system_passed"] for row in phase_rows)
    task_passed = bool(
        task_phases >= gate["minimum_passing_phases"]
        and means["fast_teacher_gain"] >= gate["minimum_fast_teacher_opportunity"]
        and means["paid_task_gain"] >= gate["minimum_paid_task_gain_vs_static_round_reference"]
        and means["paid_gain_vs_strong_cadence8"]
        >= gate["minimum_paid_gain_vs_strong_cadence8_reference"]
        and means["paid_gain_retained_vs_dwell_teacher"]
        >= gate["minimum_paid_gain_retained_vs_matched_dwell_teacher"]
        and means["paid_reporter_set_change_rate"]
        <= gate["maximum_paid_reporter_set_change_rate"]
    )
    system_passed = bool(
        task_passed and system_phases >= gate["minimum_passing_phases"]
        and means["frame_byte_reduction_vs_strong_cadence8"]
        >= gate["system_minimum_tx_plus_rx_frame_byte_reduction_vs_strong_cadence8"]
        and means["potential_slot_listen_reduction_vs_cadence8"]
        >= gate["system_minimum_potential_slot_listen_reduction_vs_cadence8"]
    )
    return {
        "mechanism": name, **means, "phase_rows": phase_rows,
        "passing_task_phases": task_phases, "passing_system_phases": system_phases,
        "task_passed": task_passed, "system_passed": system_passed,
    }


def run_temporal_fit_matrix(
    source: PreparedSpatialSource, config: Mapping[str, Any],
    base: Mapping[str, Any], task: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_temporal_fit_config(config)
    _validate_source(source)
    event = task["event_process"]
    calibration_plans = tuple(
        generate_event_plan(
            source.coords_xy, len(source.native_background), source.sigma_m,
            float(base["pilot_matrix"]["amplitude_sigma"]), event, seed=seed,
        ) for seed in FIT_SEEDS
    )
    cases, models_by_cell = [], {}
    for cell in config["fit_matrix"]["effective_cells"]:
        roster, coords, k, tree, static, sentinels = _cell_assets(
            source, base, task, cell, calibration_plans
        )
        availability = source.availability[:, roster]
        models = fit_temporal_evidence_models(source.resampled_background[:, roster], availability)
        key = (str(cell["density"]), str(cell["budget_id"]))
        models_by_cell[key] = models
        for phase in PHASES:
            shifted = {**event, "first_start_step": int(event["first_start_step"]) + phase}
            for seed in FIT_SEEDS:
                plan = generate_event_plan(
                    source.coords_xy, len(source.native_background), source.sigma_m,
                    float(base["pilot_matrix"]["amplitude_sigma"]), shifted, seed=seed,
                )
                observations = source.resampled_background[:, roster] + plan.signal[:, roster]
                cases.append(_FitCase(
                    key[0], key[1], phase, seed, plan, roster, coords, k, tree, static,
                    sentinels, observations, availability,
                    one_byte_scores(observations, availability),
                ))
    if len(cases) != config["fit_matrix"]["expected_cases"]:
        raise ValueError("temporal fit case count changed")
    selector = config["selector"]
    protocol = config["paid_transition_protocol"]["local_messages"]
    rows, raw_rows = [], []
    for case in cases:
        steps = len(case.raw_codes) - 1
        static_actions = tuple(case.static for _ in range(steps))
        round_actions = tuple(
            tuple((step * case.k + offset) % len(case.roster) for offset in range(case.k))
            for step in range(steps)
        )
        static_loss = _evaluate(
            "static_fit", static_actions, static_actions, case.plan, source, case.roster, case.k,
        )["mean_loss"]
        round_loss = _evaluate(
            "round_robin", round_actions, round_actions, case.plan, source, case.roster, case.k,
        )["mean_loss"]
        reference_arm, reference_loss = min(
            (("static_fit", static_loss), ("round_robin", round_loss)),
            key=lambda row: (row[1], row[0]),
        )
        raw_actions = _ideal_tracker_actions(
            case.raw_codes, case.coords, case.k, case.static,
            int(selector["evidence_threshold_code"]),
        )
        raw_eval = _evaluate(
            "raw_current_global_tracker", raw_actions, raw_actions,
            case.plan, source, case.roster, case.k,
        )
        fixed_rows = []
        for arm in ("spatial_moment_tree", "exact_tree_topk"):
            result = run_protocol(
                arm, case.raw_codes, case.tree, case.coords, k=case.k, static=case.static,
                sentinels=case.sentinels, trigger_code=int(selector["evidence_threshold_code"]),
                transport_config=base["transport"],
                loss_config=base["transport"]["profiles"]["no_loss"],
                seed=case.seed + int(base["transport"]["transport_seed_offset"]), cadence=8,
            )
            evaluated = _evaluate(
                f"cadence8_{arm}", result.requested_actions, result.realized_actions,
                case.plan, source, case.roster, case.k,
            )
            fixed_rows.append((arm, evaluated, result))
        fixed_name, fixed_eval, fixed = min(
            fixed_rows, key=lambda row: (row[1]["mean_loss"], row[0])
        )
        fixed_bytes = _total_frame_bytes(fixed.work)
        decision_steps = len(range(0, steps, 8))
        fixed_listen = (
            decision_steps * sum(case.tree.depth)
            * int(base["transport"]["scheduled_receive_window_us"])
        )
        raw_rows.append({
            "density": case.density, "budget_id": case.budget_id,
            "phase_offset": case.phase, "event_seed": case.seed,
            "reference_arm": reference_arm, "reference_loss": reference_loss,
            "raw_current_loss": raw_eval["mean_loss"],
            "raw_current_gain": _gain(reference_loss, raw_eval["mean_loss"]),
            "raw_current_action_change_rate": raw_eval["action_change_rate"],
            "active_target_steps": raw_eval["active_target_steps"],
        })
        models = models_by_cell[(case.density, case.budget_id)]
        for model in models:
            codes = temporal_evidence_codes(case.observations, case.availability, model)
            background_codes = temporal_evidence_codes(
                source.resampled_background[:, case.roster], case.availability, model,
            )
            fast = temporal_teacher_actions(
                codes, case.coords, k=case.k, static=case.static,
                trigger_code=int(selector["evidence_threshold_code"]),
                minimum_dwell_steps=int(selector["fast_teacher_minimum_dwell_steps"]),
            )
            dwell = temporal_teacher_actions(
                codes, case.coords, k=case.k, static=case.static,
                trigger_code=int(selector["evidence_threshold_code"]),
                minimum_dwell_steps=int(selector["persistent_teacher_and_paid_minimum_dwell_steps"]),
            )
            paid = run_temporal_transition_protocol(
                codes, case.tree, case.coords, model, k=case.k, static=case.static,
                trigger_code=int(selector["evidence_threshold_code"]),
                delta_code=int(protocol["active_delta_code"]),
                maximum_refresh_steps=int(protocol["maximum_active_refresh_steps"]),
                minimum_dwell_steps=int(selector["persistent_teacher_and_paid_minimum_dwell_steps"]),
                transport_config=base["transport"],
                loss_config=base["transport"]["profiles"]["no_loss"],
                seed=case.seed + int(base["transport"]["transport_seed_offset"]),
            )
            fast_eval = _evaluate(
                f"fast_{model.name}", fast.actions, fast.actions,
                case.plan, source, case.roster, case.k,
            )
            dwell_eval = _evaluate(
                f"dwell_{model.name}", dwell.actions, dwell.actions,
                case.plan, source, case.roster, case.k,
            )
            paid_eval = _evaluate(
                paid.arm, paid.actions.actions, paid.actions.actions,
                case.plan, source, case.roster, case.k,
            )
            fast_gain = _gain(reference_loss, fast_eval["mean_loss"])
            dwell_gain = _gain(reference_loss, dwell_eval["mean_loss"])
            paid_gain = _gain(reference_loss, paid_eval["mean_loss"])
            paid_bytes = _total_frame_bytes(paid.work)
            diagnostics = _score_diagnostics(
                codes, case.availability, case.coords, case.plan, background_codes,
            )
            rows.append({
                "mechanism": model.name, "model_sha256": model.model_sha256,
                "density": case.density, "budget_id": case.budget_id,
                "phase_offset": case.phase, "event_seed": case.seed,
                "reference_arm": reference_arm, "reference_loss": reference_loss,
                "raw_current_loss": raw_eval["mean_loss"],
                "raw_current_gain": _gain(reference_loss, raw_eval["mean_loss"]),
                "fast_teacher_loss": fast_eval["mean_loss"], "fast_teacher_gain": fast_gain,
                "dwell_teacher_loss": dwell_eval["mean_loss"], "dwell_teacher_gain": dwell_gain,
                "paid_loss": paid_eval["mean_loss"], "paid_task_gain": paid_gain,
                "strong_cadence8_arm": fixed_name,
                "strong_cadence8_loss": fixed_eval["mean_loss"],
                "paid_gain_vs_strong_cadence8": _gain(fixed_eval["mean_loss"], paid_eval["mean_loss"]),
                "paid_gain_retained_vs_dwell_teacher": (
                    paid_gain / dwell_gain if dwell_gain > 0.0 else -1.0
                ),
                "active_target_steps": paid_eval["active_target_steps"],
                "paid_reporter_set_change_rate": paid.actions.reporter_set_change_rate,
                "paid_element_turnover_rate": paid.actions.element_turnover_rate,
                "paid_mean_reporter_dwell_steps": paid.actions.mean_reporter_dwell_steps,
                **diagnostics,
                "paid_frame_bytes": paid_bytes,
                "strong_cadence8_frame_bytes": fixed_bytes,
                "frame_byte_reduction_vs_strong_cadence8": 1.0 - paid_bytes / max(fixed_bytes, 1),
                "paid_potential_slot_listen_us": paid.potential_slot_listen_us,
                "cadence8_potential_slot_listen_us": fixed_listen,
                "potential_slot_listen_reduction_vs_cadence8": (
                    1.0 - paid.potential_slot_listen_us / max(fixed_listen, 1)
                ),
                "activation_messages": paid.activation_messages,
                "deactivation_messages": paid.deactivation_messages,
                "delta_messages": paid.delta_messages, "refresh_messages": paid.refresh_messages,
                "local_update_deliveries": paid.local_update_deliveries,
                "low_rate_sensing_requests": paid.low_rate_sensing_requests,
                "low_rate_sensing_realized": paid.low_rate_sensing_realized,
                "local_filter_operation_proxy": paid.local_filter_operation_proxy,
                "fast_action_sha256": fast.action_sha256,
                "dwell_action_sha256": dwell.action_sha256,
                "paid_action_sha256": paid.actions.action_sha256,
                "transition_trace_sha256": paid.transition_trace_sha256,
                "paid_work": paid.work, "strong_cadence8_work": fixed.work,
            })
    summaries = [_summarize(str(row["name"]), rows, config["gate"])
                 for row in MODEL_DEFINITIONS]
    task_candidates = [row for row in summaries if row["task_passed"]]
    system_candidates = [row for row in summaries if row["system_passed"]]
    def select(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        return min(candidates, key=lambda row: (
            -min(phase["paid_task_gain"] for phase in row["phase_rows"]),
            -row["paid_task_gain"], -row["paid_gain_retained_vs_dwell_teacher"],
            row["paid_frame_bytes"], row["mechanism"],
        ), default=None)
    selected_task, selected_system = select(task_candidates), select(system_candidates)
    any_teacher = any(row["fast_teacher_gain"] >= config["gate"]["minimum_fast_teacher_opportunity"]
                      for row in summaries)
    if selected_system is not None:
        decision = "OPEN_CONSUMED_VALIDATION_TEMPORAL_EVIDENCE"
    elif selected_task is not None:
        decision = "TEMPORAL_TASK_SIGNAL_PASS_SYSTEM_WORK_FAIL_REWORK_DISTRIBUTED_SUMMARY"
    elif any_teacher:
        decision = "TEMPORAL_TEACHER_ONLY_ISOLATE_LOCAL_TRIGGER_AND_CONTROL_PLANE"
    else:
        decision = "CLOSE_FREIBURG_SYNTHETIC_OVERLAY_PIVOT_REAL_EVENT_ROUTE"
    model_rows = {
        f"{density}:{budget}": [model.summary() for model in models]
        for (density, budget), models in sorted(models_by_cell.items())
    }
    return {
        "schema": "autorole.spatial-event-temporal-evidence-fit-result.v1",
        "task_id": config["task_id"], "fit_cases": len(cases),
        "mechanism_count": len(MODEL_DEFINITIONS), "model_rows": model_rows,
        "raw_current_rows": raw_rows,
        "raw_current_summary": {
            "mean_gain": float(np.mean([row["raw_current_gain"] for row in raw_rows])),
            "mean_loss": float(np.mean([row["raw_current_loss"] for row in raw_rows])),
            "mean_action_change_rate": float(np.mean([
                row["raw_current_action_change_rate"] for row in raw_rows
            ])),
        },
        "candidate_rows": rows, "candidate_summaries": summaries,
        "selected_task_candidate": None if selected_task is None else selected_task["mechanism"],
        "selected_system_candidate": None if selected_system is None else selected_system["mechanism"],
        "decision": decision,
        "native_validation_values_used": False, "validation_event_seeds_used": False,
        "test_partition_used": False, "boundaries": dict(config["boundaries"]),
    }


__all__ = ["run_temporal_fit_matrix", "validate_temporal_fit_config"]

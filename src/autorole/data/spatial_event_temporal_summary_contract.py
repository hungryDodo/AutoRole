"""Frozen fit-only contract for the Freiburg temporal-summary rework."""

from __future__ import annotations

from typing import Any, Mapping

from autorole.data.spatial_event_censored_fit import CELLS, FIT_SEEDS, PHASES
from autorole.data.spatial_event_temporal_evidence import MODEL_DEFINITIONS


PARENT_IDENTITIES = {
    "temporal_config": (
        "configs/tasks/spatial_event_temporal_evidence_fit_matrix.yaml",
        "79beee4e14eb984d684b1bd5a3415a6e964a2f79827b4d731c9437d42533db7a",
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


def validate_temporal_summary_config(config: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(config)
    sections = (
        "parents", "fit_matrix", "temporal_mechanisms", "parallel_protocols",
        "information_cut", "references", "gate", "work", "boundaries",
    )
    if (
        value.get("schema") != "autorole.spatial-event-temporal-summary-fit-rework.v1"
        or value.get("task_id") != "freiburg-moving-event-temporal-summary-fit-rework-v1"
        or any(not isinstance(value.get(name), Mapping) for name in sections)
    ):
        raise ValueError("temporal summary schema, task, or section roster changed")
    for name, (path, digest) in PARENT_IDENTITIES.items():
        row = value["parents"].get(name)
        if not isinstance(row, Mapping) or (row.get("path"), row.get("sha256")) != (path, digest):
            raise ValueError("temporal summary parent config identity changed")
    parent_result = value["parents"].get("temporal_result")
    if not isinstance(parent_result, Mapping) or dict(parent_result) != {
        "path": "outputs/p1r_spatial/spatial_event_temporal_evidence_fit_matrix_v1.json",
        "sha256": "d4bf36be9d89295f61a5360794e4889f4a70693a91ac16ae5a162b1c9f290f45",
        "evidence_id": "autorole-p1r-spatial-event-temporal-evidence-fit-v1-20260903",
        "decision": "TEMPORAL_TASK_SIGNAL_PASS_SYSTEM_WORK_FAIL_REWORK_DISTRIBUTED_SUMMARY",
    }:
        raise ValueError("temporal summary parent result identity changed")
    fit = value["fit_matrix"]
    if (
        tuple(fit.get("event_seeds", ())) != FIT_SEEDS
        or tuple(fit.get("phase_offsets", ())) != PHASES
        or _cells(fit.get("effective_cells")) != CELLS
        or fit.get("expected_cases") != 72
        or fit.get("expected_candidate_rows") != 1296
        or fit.get("background") != "train_resampled_innovation_only"
        or fit.get("availability") != "native_validation_mask_without_native_values"
        or fit.get("prototype_observed_before_freeze") is not True
        or fit.get("prototype_cases") != "phase_zero_three_fit_seeds_three_cells"
        or fit.get("prototype_role") != "exploratory_gate_design_not_independent_evidence"
        or fit.get("every_variant_and_case_retained") is not True
    ):
        raise ValueError("temporal summary fit matrix or exploratory boundary changed")
    mechanisms = value["temporal_mechanisms"]
    variants = tuple(
        {"name": row.pop("id"), **row}
        for original in mechanisms.get("variants", ()) for row in [dict(original)]
    )
    if (
        variants != MODEL_DEFINITIONS
        or mechanisms.get("source")
        != "exact_models_refit_from_parent_background_calibration"
        or mechanisms.get("no_temporal_parameter_change_after_parent_result") is not True
    ):
        raise ValueError("temporal mechanism roster changed after its parent result")
    protocols = value["parallel_protocols"]
    if (
        protocols.get("cadence_steps") != 8
        or protocols.get("variants") != [
            {"id": "temporal_spatial_moment_tree_cadence8",
             "implementation": "spatial_moment_tree",
             "summary": "nine_byte_integer_spatial_moment"},
            {"id": "temporal_exact_tree_topk_cadence8",
             "implementation": "exact_tree_topk",
             "summary": "one_plus_two_k_byte_exact_topk"},
            {"id": "temporal_batched_transition_cadence8",
             "implementation": "batched_explicit_transition",
             "summary": "one_byte_latest_state_per_changed_source_plus_changed_assignment"},
        ]
        or protocols.get("batched_transition") != {
            "trigger_code": 51, "active_delta_code": 64,
            "maximum_active_refresh_steps": 8, "minimum_dwell_steps": 4,
            "evaluate_local_state_every_step": True,
            "transmit_only_at_cadence_boundary": True,
        }
        or protocols.get("loss_profile") != "no_loss"
    ):
        raise ValueError("temporal summary protocol roster changed")
    info = value["information_cut"]
    if (
        info.get("decision") != "choose_rich_reporters_for_target_step_t_plus_1"
        or info.get("local_state")
        != "current_and_past_own_available_signed_standardized_innovation_only"
        or info.get("sink_state")
        != "delivered_cadence8_summary_or_prior_delivered_explicit_state"
        or tuple(info.get("forbidden", ())) != (
            "native_validation_value", "validation_event_seed", "target_step_event_signal",
            "current_or_future_event_center", "future_background", "sealed_test_value",
            "hidden_transport_outcome",
        )
    ):
        raise ValueError("temporal summary information cut changed")
    if value["references"] != {
        "static": "lower_task_loss_whole_arm_of_static_fit_and_round_robin",
        "system": "lower_task_loss_whole_arm_of_raw_cadence8_spatial_moment_and_exact_topk",
        "task_and_work_always_from_same_reference_arm": True,
        "candidate_task_and_work_always_from_same_protocol_row": True,
    }:
        raise ValueError("temporal summary whole-arm references changed")
    if tuple(value.get("root_cause_decomposition", ())) != (
        "raw_current_to_temporal_fast_teacher",
        "temporal_fast_teacher_to_four_step_dwell_teacher",
        "four_step_dwell_teacher_to_cadence8_summary",
        "moment_compression_vs_exact_topk",
        "cadence8_summary_vs_batched_transition",
        "task_gain_vs_frame_and_receive_window_work",
    ):
        raise ValueError("temporal summary root-cause decomposition changed")
    gate = value["gate"]
    expected_gate = {
        "minimum_mean_task_gain_vs_raw_cadence8": 0.10,
        "minimum_phase_mean_task_gain_vs_raw_cadence8": 0.10,
        "minimum_cell_mean_task_gain_vs_raw_cadence8": 0.05,
        "minimum_passing_phases": 7, "phase_count": 8,
        "minimum_passing_cells": 3, "cell_count": 3,
        "maximum_reporter_set_change_rate": 0.125,
        "require_exact_low_rate_sensing_match": True,
        "maximum_temporal_filter_operation_proxy_per_realized_sample": 6.0,
        "minimum_tx_plus_rx_frame_byte_reduction_vs_raw_cadence8": 0.0,
        "minimum_actual_scheduled_receive_reduction_vs_raw_cadence8": 0.0,
        "minimum_potential_receive_slot_reduction_vs_raw_cadence8": 0.0,
        "require_every_seed_and_cell": True,
        "selection_rule": (
            "Among whole task-and-work-passing mechanism/protocol pairs, maximize minimum phase "
            "task gain, then mean task gain, minimum cell gain, frame-byte reduction, actual "
            "receive-window reduction, and lexicographic pair id."
        ),
        "if_system_pass": "open_consumed_validation_without_refit",
        "if_task_passes_work_fails": "retain_task_signal_and_research_lower_duty_cycle_protocol",
        "if_teacher_passes_summaries_fail": (
            "attribute_loss_to_cadence_or_compression_before_new_mac"
        ),
        "if_all_fail": "close_freiburg_synthetic_overlay_and_pivot_real_event_route",
    }
    if gate != expected_gate:
        raise ValueError("temporal summary gate changed")
    expected_work = (
        "low_rate_sensing_requests_and_realized", "temporal_filter_operation_proxy",
        "origin_and_relay_payload_bytes", "tx_and_rx_frame_bytes",
        "tx_and_rx_airtime_us", "actual_scheduled_receive_window_us",
        "potential_scheduled_receive_window_us", "assignment_frame_work",
    )
    if (
        tuple(value["work"].get("report_separately", ())) != expected_work
        or value["work"].get("never_sum_logical_and_physical_work") is not True
        or value["work"].get("never_call_modeled_work_energy") is not True
    ):
        raise ValueError("temporal summary work schema changed")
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
        != "outputs/p1r_spatial/spatial_event_temporal_summary_fit_rework_v1.json"
    ):
        raise ValueError("temporal summary claim boundary or output changed")
    return value


__all__ = ["PARENT_IDENTITIES", "validate_temporal_summary_config"]

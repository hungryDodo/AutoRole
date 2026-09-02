"""Frozen contract for the bounded event-triggered reporter-renewal pilot."""

from __future__ import annotations

from typing import Any, Mapping


TRIGGER_ARMS = (
    "static_fit",
    "round_robin",
    "cadence_1_spatial_moment_tree",
    "fixed_8_spatial_moment_tree",
    "fixed_8_exact_tree_topk",
    "fixed_8_fixed_sentinel_tracker",
    "event_triggered_persistent",
    "event_triggered_reset_state",
    "event_triggered_wrong_coordinate",
)

EFFECTIVE_CELLS = (
    ("native_full", "fixed_k_4", 4),
    ("native_full", "fixed_fraction_20pct", 8),
    ("geometry_farthest_half", "fixed_k_4", 4),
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


def validate_event_triggered_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Reject drift from the single pre-validation event-triggered design."""
    value = dict(config)
    required = (
        "parent_phase_audit", "local_trigger", "sink_state", "fit", "validation",
        "arms", "gate", "work", "boundaries",
    )
    if (
        value.get("schema") != "autorole.spatial-event-triggered-renewal-pilot.v1"
        or value.get("task_id")
        != "native-freiburg-moving-gaussian-local-triggered-reporter-renewal-v1"
        or any(not isinstance(value.get(name), Mapping) for name in required)
    ):
        raise ValueError("event-triggered schema, task, or section roster changed")
    parent = value["parent_phase_audit"]
    expected_parent = {
        "config_path": "configs/tasks/spatial_event_reporter_lease_phase_pilot.yaml",
        "config_sha256": "129db40830aa5c8af2cbb3c9753c26e92f721ca1aa82745a149705accccd8b4c",
        "result_path": "outputs/p1r_spatial/spatial_event_reporter_lease_phase_pilot_v1.json",
        "result_sha256": "fa0fddda7895570d1e09572da0c0051365e7c79944579d8031adf3f71fd35c07",
        "evidence_id": "autorole-p1r-spatial-event-reporter-lease-phase-v1-20260902",
        "selected_fixed_cadence": 8,
        "parent_passing_phases": 1,
        "parent_phase_count": 8,
    }
    if any(parent.get(name) != expected for name, expected in expected_parent.items()):
        raise ValueError("event-triggered parent evidence identity changed")
    trigger = value["local_trigger"]
    if (
        trigger.get("score_codec")
        != "inherited_uint8_absolute_standardized_innovation_plus_event"
        or int(trigger.get("active_threshold_code", -1)) != 51
        or trigger.get("fire_on_inactive_to_active_crossing") is not True
        or trigger.get("fire_on_abs_change_from_last_transmission_at_least_delta") is not True
        or int(trigger.get("maximum_silence_while_active_steps", 0)) != 8
        or trigger.get("unavailable_nodes_do_not_transmit") is not True
        or trigger.get("sender_state_updates_on_local_transmit_attempt_without_ack") is not True
        or tuple(trigger.get("local_state", ())) != (
            "previous_score_code", "last_transmitted_score_code", "last_transmit_step",
        )
        or tuple(trigger.get("forbidden", ())) != (
            "peer_score", "global_event_state", "future_value", "hidden_transport_outcome",
        )
    ):
        raise ValueError("event-triggered local information cut changed")
    sink = value["sink_state"]
    if (
        int(sink.get("cache_ttl_steps", 0)) != 8
        or sink.get("prune_only_at_delivered_update_cut") is not True
        or sink.get("tracker_velocity_divides_by_elapsed_update_steps") is not True
        or sink.get("prediction_target") != "next_step"
        or sink.get("no_update") != "hold_last_reporter_set"
        or sink.get("reset_ablation")
        != "same_delivered_uplink_current_updates_only_fresh_tracker_each_update"
        or sink.get("assignment") != "paid_finite_hop_unicast_on_each_delivered_update_cut"
    ):
        raise ValueError("event-triggered sink state changed")
    fit = value["fit"]
    if (
        tuple(fit.get("event_seeds", ())) != (202609201, 202609211, 202609219)
        or tuple(fit.get("phase_offsets", ())) != tuple(range(8))
        or tuple(fit.get("delta_code_candidates", ())) != (8, 16, 32, 64)
        or fit.get("select") != "largest_delta_meeting_all_fit_guards"
        or fit.get("background") != "zero_background_event_signal_only"
        or fit.get("availability") != "all_nodes_available"
        or fit.get("transport_profile") != "no_loss"
        or float(fit.get("minimum_task_gain_retained_vs_cadence_1", 0)) != 0.80
        or float(fit.get("minimum_tx_plus_rx_frame_reduction_vs_cadence_1", 0)) != 0.75
        or int(fit.get("minimum_passing_cells_per_seed", 0)) != 2
        or int(fit.get("cells_per_seed", 0)) != 3
        or int(fit.get("minimum_passing_fit_seeds_per_phase", 0)) != 2
        or int(fit.get("fit_seeds_per_phase", 0)) != 3
        or int(fit.get("minimum_passing_fit_phases", 0)) != 7
        or int(fit.get("fit_phase_count", 0)) != 8
        or fit.get("no_validation_outcome_used_for_selection") is not True
    ):
        raise ValueError("event-triggered fit boundary changed")
    validation = value["validation"]
    if (
        tuple(validation.get("event_seeds", ()))
        != (202609223, 202609233, 202609241, 202609251, 202609263)
        or tuple(validation.get("phase_offsets", ())) != tuple(range(8))
        or _cells(validation.get("effective_cells")) != EFFECTIVE_CELLS
        or validation.get("background") != "native_validation"
        or validation.get("transport_profile") != "no_loss"
        or validation.get("selected_delta_is_frozen_before_validation") is not True
        or int(validation.get("expected_case_groups", 0)) != 120
        or validation.get("test_partition_used") is not False
    ):
        raise ValueError("event-triggered validation matrix changed")
    arms = value["arms"]
    if (
        tuple(arms.get("roster", ())) != TRIGGER_ARMS
        or arms.get("whole_static_reference")
        != "lower_task_loss_of_static_fit_and_round_robin"
        or arms.get("reset_uplink_must_exactly_match_candidate") is not True
        or arms.get("wrong_coordinate_uplink_must_exactly_match_candidate") is not True
        or arms.get("exact_topk_and_sentinel_are_prior_art_controls") is not True
    ):
        raise ValueError("event-triggered arm roster changed")
    gate = value["gate"]
    expected_gate = {
        "minimum_task_gain_vs_whole_static_reference": 0.10,
        "minimum_cadence_1_gain_retained": 0.80,
        "minimum_tx_plus_rx_frame_reduction_vs_cadence_1": 0.75,
        "minimum_task_gain_vs_best_fixed_8_control": 0.05,
        "maximum_frame_byte_ratio_vs_same_best_fixed_8_control": 1.0,
        "minimum_gain_over_wrong_coordinates": 0.05,
        "minimum_persistent_state_removed_gain": 0.10,
        "minimum_passing_cells_per_seed": 2,
        "cells_per_seed": 3,
        "minimum_passing_seeds_per_phase": 4,
        "seeds_per_phase": 5,
        "minimum_passing_phases": 7,
        "phase_count": 8,
    }
    if (
        any(float(gate.get(name, -1)) != target for name, target in expected_gate.items())
        or gate.get("require_full_denominators") is not True
    ):
        raise ValueError("event-triggered gate changed")
    work = value["work"]
    if (
        work.get("low_rate_sensing") != "all_nodes_every_step_unchanged"
        or work.get("rich_sensing") != "at_most_k_held_reporters_every_target_step"
        or work.get("report_logical_and_physical_separately") is not True
        or work.get("primary")
        != "total_tx_plus_rx_frame_bytes_including_data_ack_and_retries"
        or work.get("never_call_modeled_work_energy") is not True
    ):
        raise ValueError("event-triggered work boundary changed")
    boundaries = value["boundaries"]
    if (
        any(boundaries.get(name) is not True for name in (
            "development_only", "consumed_validation_replay", "synthetic_event_truth",
            "phase_shift_is_counterfactual",
        ))
        or any(boundaries.get(name) is not False for name in (
            "native_event_claim", "measured_radio_or_energy", "learner_or_simulator_used",
            "role_necessity_claim", "firmware_or_hardware_used",
        ))
        or value.get("output_json")
        != "outputs/p1r_spatial/spatial_event_triggered_renewal_pilot_v1.json"
    ):
        raise ValueError("event-triggered claim boundary or output changed")
    return value


__all__ = ["EFFECTIVE_CELLS", "TRIGGER_ARMS", "validate_event_triggered_config"]

"""Validation for the train-only predictive-belief mechanism matrix."""

from __future__ import annotations

from typing import Any, Mapping


PHASES = tuple(range(8))
TUNE_SEEDS = (202609361, 202609369, 202609377, 202609389, 202609397)
FIT_SEEDS = (202609281, 202609289, 202609303)
CELLS = (
    ("native_full", "fixed_k_4", 4),
    ("native_full", "fixed_fraction_20pct", 8),
    ("geometry_farthest_half", "fixed_k_4", 4),
)
PAID_ARMS = (
    "raw_current_spatial_moment",
    "raw_current_exact_topk",
    "position_only_spatial_moment",
    "position_only_exact_topk",
    "kalman_expected_capture_spatial_moment",
    "alpha_beta_exact_topk",
    "kalman_nearest_exact_topk",
    "kalman_expected_capture_exact_topk",
    "kalman_information_gain_exact_topk",
)
CANDIDATE_ARMS = PAID_ARMS[5:]
PAID_DIAGNOSTIC_ARMS = PAID_ARMS[2:5]
CONTEXT_ARMS = ("static_fit", "round_robin")
DIAGNOSTIC_ARMS = (
    "privileged_current_truth_center",
    "illegal_cadence_action_oracle",
)
ALL_ARMS = CONTEXT_ARMS + PAID_ARMS + DIAGNOSTIC_ARMS


def _cells(value: object) -> tuple[tuple[str, str, int], ...]:
    if not isinstance(value, list):
        return ()
    try:
        return tuple(
            (str(row["density"]), str(row["budget_id"]), int(row["expected_k"]))
            for row in value
        )
    except (KeyError, TypeError, ValueError):
        return ()


def _float_tuple(value: object) -> tuple[float, ...]:
    if not isinstance(value, list):
        return ()
    try:
        return tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return ()


def validate_predictive_belief_config(config: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(config)
    sections = (
        "parents",
        "data_semantics",
        "paired_matrix",
        "mechanisms",
        "information_cut",
        "gate",
        "root_cause_contrasts",
        "boundaries",
    )
    if (
        value.get("schema") != "autorole.spatial-event-predictive-belief-train.v1"
        or value.get("task_id") != "freiburg-predictive-belief-fit-v1"
        or any(not isinstance(value.get(section), Mapping) for section in sections)
    ):
        raise ValueError("predictive-belief schema, task, or section roster changed")
    expected_parents = {
        "task_config": (
            "configs/tasks/spatial_event_opportunity_pilot.yaml",
            "e556afb77536031761d57389052d25a0292a6f23359bf7bb692a9ff855e2a822",
        ),
        "finite_hop_config": (
            "configs/tasks/spatial_event_finite_hop_pilot.yaml",
            "6976f8ff425bf4dfd8f519dd00cff1076a3465cca8eda2999fdf0f4acf1a2917",
        ),
        "temporal_root_cause_config": (
            "configs/tasks/spatial_event_temporal_root_cause_train.yaml",
            "6e92d99d76949db78348b34d8c29ec10cdd19f2c2e07fbc99f92a4a10c4bd1c5",
        ),
    }
    actual_parents = {
        name: (row.get("path"), row.get("sha256"))
        for name, row in value["parents"].items()
        if isinstance(row, Mapping)
    }
    if actual_parents != expected_parents:
        raise ValueError("predictive-belief parent identity changed")
    data = value["data_semantics"]
    if (
        data.get("source") != "freiburg_weather"
        or data.get("channel") != "Ta_deg_C"
        or data.get("outer_split") != "train_only"
        or data.get("contiguous_calibration_fraction") != {"numerator": 4, "denominator": 5}
        or int(data.get("predictor_fit_rows", 0)) != 512
        or tuple(data.get("predictor_fit_event_seeds", ())) != FIT_SEEDS
        or tuple(data.get("predictor_fit_phase_offsets", ())) != PHASES
        or data.get("fit_and_tune_event_seeds_disjoint") is not True
        or data.get("outer_train_background_already_consumed_for_method_development") is not True
        or data.get("counterfactual_tune_event_seeds_unconsumed_before_method_commit") is not True
        or set(FIT_SEEDS) & set(TUNE_SEEDS)
        or int(data.get("validation_rows_used", -1)) != 0
        or int(data.get("test_rows_used", -1)) != 0
    ):
        raise ValueError("predictive-belief data boundary changed")
    matrix = value["paired_matrix"]
    if (
        tuple(matrix.get("tune_event_seeds", ())) != TUNE_SEEDS
        or tuple(matrix.get("phase_offsets", ())) != PHASES
        or _cells(matrix.get("effective_cells")) != CELLS
        or matrix.get("transport_profile") != "no_loss"
        or int(matrix.get("cadence_steps", 0)) != 8
        or int(matrix.get("expected_case_groups", 0)) != 120
        or int(matrix.get("expected_arm_rows", 0)) != 1560
        or matrix.get(
            "every_arm_uses_identical_background_event_availability_and_transport_key_per_case"
        ) is not True
    ):
        raise ValueError("predictive-belief paired matrix changed")
    mechanisms = value["mechanisms"]
    if (
        tuple(mechanisms.get("paid_roster", ())) != PAID_ARMS
        or tuple(mechanisms.get("candidate_roster", ())) != CANDIDATE_ARMS
        or tuple(mechanisms.get("paid_diagnostic_roster", ())) != PAID_DIAGNOSTIC_ARMS
        or tuple(mechanisms.get("context_roster", ())) != CONTEXT_ARMS
        or tuple(mechanisms.get("diagnostic_roster", ())) != DIAGNOSTIC_ARMS
        or _float_tuple(mechanisms.get("alpha_beta_grid", {}).get("alpha"))
        != (0.25, 0.5, 0.75, 1.0)
        or _float_tuple(mechanisms.get("alpha_beta_grid", {}).get("beta"))
        != (0.0, 0.25, 0.5, 1.0)
        or _float_tuple(mechanisms.get("kalman_grid", {}).get(
            "process_variance_over_sigma2"
        )) != (0.0001, 0.001, 0.01)
        or _float_tuple(mechanisms.get("kalman_grid", {}).get(
            "observation_variance_over_sigma2"
        )) != (0.01, 0.1, 1.0)
        or _float_tuple(mechanisms.get("information_gain_weights"))
        != (0.1, 0.5, 1.0, 2.0)
        or int(mechanisms.get("belief_validity", {}).get(
            "minimum_summary_weight", 0
        )) != 1
        or int(mechanisms.get("belief_validity", {}).get("minimum_contributors", 0)) != 1
        or int(mechanisms.get("belief_validity", {}).get(
            "reset_after_rejected_cuts", 0
        )) != 1
        or mechanisms.get("belief_validity", {}).get(
            "validity_uses_existing_per_node_trigger_only"
        ) is not True
        or mechanisms.get("selection_horizon")
        != "mean_capture_over_next_eight_held_targets"
    ):
        raise ValueError("predictive-belief mechanism grid changed")
    information = value["information_cut"]
    if (
        information.get("decision")
        != "choose_rich_reporters_for_steps_t_plus_1_through_next_cadence"
        or information.get("state") != "reset_for_each_fit_or_tune_event_case"
        or set(information.get("forbidden", ())) != {
            "target_or_future_event_signal_for_paid_arms",
            "current_hidden_event_center_for_paid_arms",
            "tune_outcomes_during_parameter_fit",
            "validation_or_test_values",
            "hidden_transport_outcome",
        }
        or information.get("privileged_current_truth_center_is_diagnostic_only") is not True
        or information.get("illegal_cadence_action_oracle_is_diagnostic_only") is not True
    ):
        raise ValueError("predictive-belief information cut changed")
    gate = value["gate"]
    if (
        gate.get("reference")
        != "per_case_lower_task_loss_whole_arm_of_raw_moment_and_raw_exact"
        or float(gate.get("minimum_mean_task_gain", -1.0)) != 0.10
        or gate.get("require_nonnegative_phase_zero_gain") is not True
        or int(gate.get("minimum_positive_phase_count", 0)) != 6
        or int(gate.get("phase_count", 0)) != 8
        or int(gate.get("minimum_positive_seed_count", 0)) != 4
        or int(gate.get("seed_count", 0)) != 5
        or int(gate.get("minimum_positive_cell_count", 0)) != 3
        or int(gate.get("cell_count", 0)) != 3
        or gate.get("require_pooled_tx_plus_rx_frame_bytes_nonincrease") is not True
        or gate.get("require_pooled_actual_receive_window_nonincrease") is not True
        or gate.get("require_every_case_and_full_active_denominator") is not True
    ):
        raise ValueError("predictive-belief gate changed")
    boundaries = value["boundaries"]
    if (
        boundaries.get("exploratory_train_only") is not True
        or boundaries.get("synthetic_event_truth") is not True
        or boundaries.get("native_temporal_background_and_coordinates") is not True
        or boundaries.get("diagnostics_admission_eligible") is not False
        or any(boundaries.get(name) is not False for name in (
            "validation_or_test_used",
            "native_event_claim",
            "measured_radio_or_energy",
            "role_necessity_claim",
            "learner_simulator_firmware_or_hardware_used",
        ))
        or value.get("output_json")
        != "outputs/p1r_spatial/spatial_event_predictive_belief_train_v1.json"
    ):
        raise ValueError("predictive-belief evidence boundary or output changed")
    return value


__all__ = [
    "ALL_ARMS",
    "CANDIDATE_ARMS",
    "CELLS",
    "CONTEXT_ARMS",
    "DIAGNOSTIC_ARMS",
    "FIT_SEEDS",
    "PAID_ARMS",
    "PAID_DIAGNOSTIC_ARMS",
    "PHASES",
    "TUNE_SEEDS",
    "validate_predictive_belief_config",
]

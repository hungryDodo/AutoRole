"""Frozen configuration checks for temporal-summary consumed validation."""

from __future__ import annotations

from typing import Any, Mapping


VALIDATION_SEEDS = (202609223, 202609233, 202609241, 202609251, 202609263)
PHASES = tuple(range(8))
CELLS = (
    ("native_full", "fixed_k_4", 4),
    ("native_full", "fixed_fraction_20pct", 8),
    ("geometry_farthest_half", "fixed_k_4", 4),
)
PROFILES = ("no_loss", "synthetic_stress")
ARMS = (
    "static_fit",
    "round_robin",
    "raw_spatial_moment_cadence8",
    "raw_exact_topk_cadence8",
    "primary_ewma_a3_4_spatial_moment_cadence8",
    "diagnostic_ewma_a3_4_exact_topk_cadence8",
    "diagnostic_fir_mean_w4_spatial_moment_cadence8",
    "control_wrong_coordinate_ewma_a3_4_moment_cadence8",
    "control_causal_node_lag_ewma_a3_4_moment_cadence8",
)

PARENTS = {
    "summary_config": (
        "configs/tasks/spatial_event_temporal_summary_fit_rework.yaml",
        "8518145f4835cfe69c61d04423d14da6987ead4c60c7444dd500884652a06590",
    ),
    "summary_result": (
        "outputs/p1r_spatial/spatial_event_temporal_summary_fit_rework_v1.json",
        "4fa9df24b25e72421e66491975109509c8983ab8b4dfc319357b46ac0f03be27",
    ),
    "temporal_result": (
        "outputs/p1r_spatial/spatial_event_temporal_evidence_fit_matrix_v1.json",
        "d4bf36be9d89295f61a5360794e4889f4a70693a91ac16ae5a162b1c9f290f45",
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


def validate_temporal_summary_validation_config(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    value = dict(config)
    required = (
        "parents", "validation_matrix", "parallel_arms", "information_cut",
        "gate", "root_cause_decomposition", "work", "boundaries",
    )
    if (
        value.get("schema")
        != "autorole.spatial-event-temporal-summary-consumed-validation.v1"
        or value.get("task_id")
        != "freiburg-moving-event-temporal-summary-consumed-validation-v1"
        or any(not isinstance(value.get(name), Mapping) for name in required)
    ):
        raise ValueError("temporal-summary validation schema or sections changed")

    parents = value["parents"]
    for name, (path, digest) in PARENTS.items():
        row = parents.get(name)
        if not isinstance(row, Mapping) or (row.get("path"), row.get("sha256")) != (
            path, digest,
        ):
            raise ValueError(f"temporal-summary validation parent changed: {name}")
    summary = parents["summary_result"]
    if (
        summary.get("evidence_id")
        != "autorole-p1r-spatial-event-temporal-summary-fit-v1-20260903"
        or summary.get("selected_system_candidate")
        != "ewma_a3_4:temporal_spatial_moment_tree_cadence8"
    ):
        raise ValueError("fit-selected temporal-summary identity changed")

    matrix = value["validation_matrix"]
    if (
        tuple(matrix.get("event_seeds", ())) != VALIDATION_SEEDS
        or tuple(matrix.get("phase_offsets", ())) != PHASES
        or _cells(matrix.get("effective_cells")) != CELLS
        or tuple(matrix.get("transport_profiles", ())) != PROFILES
        or matrix.get("expected_case_groups") != 240
        or matrix.get("expected_arm_rows") != 2160
        or matrix.get("background") != "native_validation_innovations"
        or matrix.get("synthetic_event_truth") != "paired_counterfactual_overlay"
        or matrix.get("consumed_validation") is not True
        or matrix.get("refit_or_reselection_permitted") is not False
        or matrix.get("test_partition_used") is not False
    ):
        raise ValueError("temporal-summary validation matrix changed")

    arms = value["parallel_arms"]
    if (
        arms.get("cadence_steps") != 8
        or tuple(arms.get("roster", ())) != ARMS
        or arms.get("primary") != "primary_ewma_a3_4_spatial_moment_cadence8"
        or arms.get("whole_system_reference")
        != "lower_task_loss_whole_arm_of_raw_moment_and_raw_exact_topk"
        or arms.get("diagnostics_must_not_replace_primary_after_outcomes") is not True
        or arms.get("temporal_models_refit_from_train_resampled_background_only") is not True
        or arms.get("temporal_model_hashes_must_match_parent") is not True
        or tuple(arms.get("causal_node_lag_steps", ())) != tuple(range(1, 9))
        or arms.get("causal_node_lag_semantics")
        != "past_only_per_node_delay_without_wraparound"
    ):
        raise ValueError("temporal-summary validation arm roster changed")

    cut = value["information_cut"]
    if (
        cut.get("decision") != "choose_rich_reporters_for_target_step_t_plus_1"
        or cut.get("local_state")
        != "train_fitted_filter_of_current_and_past_own_available_innovation"
        or cut.get("sink_state")
        != "summaries_delivered_at_current_cadence_boundary_and_held_state"
        or tuple(cut.get("forbidden", ())) != (
            "future_validation_value", "target_step_event_signal",
            "current_or_future_event_center", "test_partition",
            "hidden_transport_outcome", "validation_fitted_parameter",
            "post_outcome_arm_reselection",
        )
    ):
        raise ValueError("temporal-summary validation information cut changed")

    expected_gate = {
        "primary_profile": "no_loss",
        "minimum_mean_task_gain_vs_whole_raw_reference": 0.10,
        "minimum_phase_mean_task_gain": 0.10,
        "minimum_passing_phases": 7,
        "phase_count": 8,
        "minimum_seed_mean_task_gain": 0.10,
        "minimum_passing_seeds": 4,
        "seed_count": 5,
        "minimum_cell_mean_task_gain": 0.05,
        "minimum_passing_cells": 3,
        "cell_count": 3,
        "minimum_gain_over_wrong_coordinates": 0.05,
        "minimum_gain_over_causal_node_lag": 0.05,
        "minimum_stress_mean_task_gain": 0.05,
        "require_frame_bytes_nonincrease": True,
        "require_actual_receive_window_nonincrease": True,
        "work_nonincrease_scope": "pooled_total_with_casewise_counts_reported",
        "require_low_rate_sensing_exact_match": True,
        "require_full_denominator_and_every_case": True,
        "if_pass": "define_fresh_freiburg_temporal_deployment_boundary",
        "if_task_pass_spatial_fail": "retain_temporal_controller_without_spatial_claim",
        "if_no_loss_pass_stress_fail": (
            "research_loss_robust_summary_without_reselecting_validation_arm"
        ),
        "if_primary_fail_secondary_positive": (
            "diagnose_codec_but_do_not_promote_diagnostic_on_validation"
        ),
        "if_all_fail": (
            "pivot_to_real_labelled_event_route_using_daphnet_and_new_source_research"
        ),
    }
    if value["gate"] != expected_gate:
        raise ValueError("temporal-summary validation gate changed")

    causes = value["root_cause_decomposition"]
    if tuple(causes) != (
        "temporal_filter_effect", "codec_effect", "filter_family_effect",
        "geometry_effect", "temporal_alignment_effect", "transport_stress_effect",
        "data_axes",
    ) or tuple(causes.get("data_axes", ())) != (
        "event_seed", "onset_phase", "density", "sensing_budget",
    ):
        raise ValueError("temporal-summary root-cause decomposition changed")

    boundaries = value["boundaries"]
    true_fields = (
        "development_only", "consumed_validation_replay", "synthetic_event_truth",
        "native_coordinates_and_validation_innovations",
    )
    false_fields = (
        "fresh_confirmatory_evidence", "native_event_claim", "measured_radio_or_energy",
        "learner_or_simulator_used", "role_necessity_claim", "firmware_or_hardware_used",
    )
    if (
        any(boundaries.get(name) is not True for name in true_fields)
        or any(boundaries.get(name) is not False for name in false_fields)
        or value.get("output_json")
        != "outputs/p1r_spatial/spatial_event_temporal_summary_validation_v1.json"
    ):
        raise ValueError("temporal-summary validation boundary or output changed")
    return value


__all__ = [
    "ARMS", "CELLS", "PARENTS", "PHASES", "PROFILES", "VALIDATION_SEEDS",
    "validate_temporal_summary_validation_config",
]

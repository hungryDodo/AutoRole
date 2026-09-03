"""Validation for the bounded contiguous-temporal root-cause matrix."""

from __future__ import annotations

from typing import Any, Mapping

from autorole.data.spatial_event_temporal_root_cause_models import MODEL_NAMES


PHASES = tuple(range(8))
TUNE_SEEDS = (202609311, 202609319, 202609327, 202609341, 202609353)
CELLS = (
    ("native_full", "fixed_k_4", 4),
    ("native_full", "fixed_fraction_20pct", 8),
    ("geometry_farthest_half", "fixed_k_4", 4),
)
DECODERS = ("spatial_moment_tree", "exact_tree_topk")
ARMS = ("static_fit", "round_robin") + tuple(
    f"{model}:{decoder}"
    for model in ("raw_current",) + MODEL_NAMES
    for decoder in DECODERS
)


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


def validate_temporal_root_cause_config(config: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(config)
    sections = (
        "parents", "data_semantics", "paired_matrix", "mechanisms", "decoders",
        "information_cut", "gate", "root_cause_contrasts", "boundaries",
    )
    if (
        value.get("schema") != "autorole.spatial-event-temporal-root-cause-train.v1"
        or value.get("task_id") != "freiburg-contiguous-temporal-semantics-fit-v1"
        or any(not isinstance(value.get(section), Mapping) for section in sections)
    ):
        raise ValueError("temporal root-cause schema, task, or section roster changed")
    expected_parents = {
        "task_config": (
            "configs/tasks/spatial_event_opportunity_pilot.yaml",
            "e556afb77536031761d57389052d25a0292a6f23359bf7bb692a9ff855e2a822",
        ),
        "finite_hop_config": (
            "configs/tasks/spatial_event_finite_hop_pilot.yaml",
            "6976f8ff425bf4dfd8f519dd00cff1076a3465cca8eda2999fdf0f4acf1a2917",
        ),
    }
    if {
        name: (row.get("path"), row.get("sha256"))
        for name, row in value["parents"].items() if isinstance(row, Mapping)
    } != expected_parents:
        raise ValueError("temporal root-cause parent identity changed")
    data = value["data_semantics"]
    if (
        data.get("source") != "freiburg_weather" or data.get("channel") != "Ta_deg_C"
        or data.get("outer_split") != "train_only"
        or data.get("preserve_native_time_order") is not True
        or data.get("temporal_state_reset_at_inner_boundary") is not True
        or data.get("calibration_fraction") != {"numerator": 4, "denominator": 5}
        or int(data.get("minimum_rows_per_inner_block", 0)) != 64
        or int(data.get("minimum_observed_innovations_per_node_per_inner_block", 0)) != 32
        or not str(data.get("split_selection_basis", "")).startswith(
            "Train-mask-only availability preflight."
        )
        or float(data.get("clip_abs_innovation_sigma", 0.0)) != 4.0
        or int(data.get("validation_rows_used", -1)) != 0
        or int(data.get("test_rows_used", -1)) != 0
    ):
        raise ValueError("temporal root-cause data semantics changed")
    matrix = value["paired_matrix"]
    if (
        tuple(matrix.get("tune_event_seeds", ())) != TUNE_SEEDS
        or tuple(matrix.get("static_fit_event_seeds", ()))
        != (202609271, 202609277, 202609283)
        or tuple(matrix.get("phase_offsets", ())) != PHASES
        or _cells(matrix.get("effective_cells")) != CELLS
        or matrix.get("transport_profile") != "no_loss"
        or int(matrix.get("cadence_steps", 0)) != 8
        or int(matrix.get("expected_case_groups", 0)) != 120
        or int(matrix.get("expected_arm_rows", 0)) != 1680
        or matrix.get("every_arm_uses_identical_background_event_and_transport_key_per_case")
        is not True
    ):
        raise ValueError("temporal root-cause paired matrix changed")
    mechanisms = value["mechanisms"]
    if (
        int(mechanisms.get("iid_resample_seed", 0)) != 202609307
        or tuple(mechanisms.get("roster", ())) != ("raw_current",) + MODEL_NAMES
        or tuple(mechanisms.get("candidate_roster", ())) != MODEL_NAMES[1:]
        or float(mechanisms.get("calibration_quantile", 0.0)) != 0.95
        or float(mechanisms.get("calibration_quantile_target_score", 0.0)) != 2.0
        or float(mechanisms.get("maximum_score", 0.0)) != 10.0
    ):
        raise ValueError("temporal root-cause mechanism roster changed")
    decoders = value["decoders"]
    if (
        tuple(decoders.get("roster", ())) != DECODERS
        or decoders.get("candidate_decoder") != "spatial_moment_tree"
        or decoders.get("exact_tree_topk_is_diagnostic") is not True
        or decoders.get("selector_comparisons_hold_decoder_fixed") is not True
        or decoders.get("decoder_comparisons_hold_selector_fixed") is not True
    ):
        raise ValueError("temporal root-cause decoder comparison changed")
    information = value["information_cut"]
    forbidden = set(information.get("forbidden", ()))
    if (
        information.get("decision") != "choose_rich_reporters_for_target_step_t_plus_1"
        or information.get("state")
        != "reset_at_calibration_tune_boundary_and_each_event_case"
        or forbidden != {
            "tune_future_value", "target_step_event_signal", "event_center",
            "validation_or_test_value", "hidden_transport_outcome",
            "tune_fitted_threshold_or_ar_parameter",
        }
    ):
        raise ValueError("temporal root-cause information cut changed")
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
        or gate.get("require_full_active_denominator_and_every_case") is not True
    ):
        raise ValueError("temporal root-cause decision gate changed")
    boundaries = value["boundaries"]
    if (
        boundaries.get("exploratory_train_only") is not True
        or boundaries.get("synthetic_event_truth") is not True
        or boundaries.get("native_temporal_background_and_coordinates") is not True
        or any(boundaries.get(name) is not False for name in (
            "validation_or_test_used", "fresh_confirmatory_evidence", "native_event_claim",
            "measured_radio_or_energy", "role_necessity_claim",
            "learner_simulator_firmware_or_hardware_used",
        ))
        or value.get("output_json")
        != "outputs/p1r_spatial/spatial_event_temporal_root_cause_train_v1.json"
    ):
        raise ValueError("temporal root-cause claim boundary or output changed")
    return value


__all__ = [
    "ARMS", "CELLS", "DECODERS", "PHASES", "TUNE_SEEDS",
    "validate_temporal_root_cause_config",
]

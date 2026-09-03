"""Frozen configuration boundary for the Örebro native-event pilot."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import yaml

from autorole.data.orebro_3dsen import ARCHIVE_SHA256
from autorole.data.orebro_event_features import FEATURES


SCHEMA = "autorole.orebro-native-event-feature-pilot.v1"
ARMS = ("exact_train_static", "round_robin_cache", "persistent_score_probe")


def _exact_list(value: object, expected: Iterable[object], label: str) -> list[object]:
    result = list(value) if isinstance(value, list) else []
    if result != list(expected):
        raise ValueError(f"Örebro {label} changed")
    return result


def validate_orebro_event_pilot_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("Örebro event-pilot schema changed")
    source = value.get("source", {})
    if source != {
        "dataset": "orebro_3dsen",
        "archive_sha256": ARCHIVE_SHA256,
        "source_commit": "d5a55a0fc5e77b95456fbb7be62bc8154508dbee",
        "rights": "GNU GPL-3.0",
    }:
        raise ValueError("Örebro event-pilot source identity changed")
    split = value.get("split", {})
    _exact_list(split.get("train_experiments"), [1, 2, 3, 6, 8, 9], "train split")
    _exact_list(split.get("validation_experiments"), [5, 7], "validation split")
    _exact_list(split.get("unopened_test_experiments"), [4, 10], "test boundary")
    task = value.get("task", {})
    if task != {
        "target": "nominal_source_cell_C_xyz",
        "metric": "euclidean_grid_cell_distance",
        "secondary_metric": "exact_source_cell_accuracy",
        "aggregation": "equal_weight_whole_experiment",
        "scored_phase": "release_only",
        "early_release_seconds": 600,
        "release_start_s": 600.0,
        "release_end_s": 6000.0,
        "policy_knows_release_label": False,
        "source_condition_and_location_evaluator_only": True,
    }:
        raise ValueError("Örebro event-pilot task semantics changed")
    features = value.get("features", {})
    _exact_list(features.get("mechanisms"), FEATURES, "feature mechanisms")
    _exact_list(features.get("window_seconds"), [30, 300], "window roster")
    bout = features.get("bout", {})
    if (
        features.get("window_semantics") != "causal_nonoverlapping_native_time_blocks"
        or features.get("minimum_sample_coverage") != 0.98
        or bout.get("raw_ewma_half_life_s") != 2.5
        or bout.get("derivative_ewma_half_life_s") != 0.3
        or bout.get("state_semantics")
        != "continuous_within_experiment_reset_only_at_experiment_boundary"
    ):
        raise ValueError("Örebro bout state semantics changed")
    _exact_list(
        bout.get("amplitude_threshold_grid_ppm_per_s"),
        [0.005, 0.01, 0.03, 0.045, 0.1, 0.2],
        "bout threshold grid",
    )
    _exact_list(
        features.get("fusion", {}).get("variance_weight_grid"),
        [0.25, 0.5, 0.75],
        "fusion grid",
    )
    control = value.get("budgeted_control", {})
    _exact_list(control.get("reporter_budgets"), [4, 5], "reporter budgets")
    _exact_list(control.get("arms"), ARMS, "arm roster")
    _exact_list(
        control.get("cache_decay_grid"),
        [0.0, 0.25, 0.5, 0.75, 0.9, 1.0],
        "decay grid",
    )
    _exact_list(control.get("probe_count_grid"), [1, 2], "probe grid")
    if (
        control.get("payload_bytes_per_report") != 4
        or control.get("persistent_initialization") != "same_feature_exact_train_static"
        or control.get("action_cut")
        != "select_nodes_before_current_block_then_update_only_from_selected_block"
        or control.get("decoder")
        != "argmax_latest_observed_feature_with_unseen_nodes_excluded"
        or control.get("persistent_selector")
        != "oldest_probes_then_decayed_cached_feature_exploitation"
        or control.get("reset") != "every_experiment"
    ):
        raise ValueError("Örebro causal acquisition boundary changed")
    if value.get("selection") != {
        "primary_candidate": "train_best_persistent_score_probe",
        "tie_break": [
            "mean_train_grid_error",
            "compute_proxy_ops",
            "window_seconds",
            "reporter_budget",
            "mechanism",
        ],
        "validation_reference": (
            "strongest_whole_exact_static_or_round_robin_same_window_and_budget"
        ),
    }:
        raise ValueError("Örebro train-only selection rule changed")
    if value.get("gate") != {
        "minimum_mean_gain": 0.15,
        "minimum_positive_validation_experiments": 2,
        "minimum_experiments_meeting_gain": 2,
        "maximum_compute_proxy_ratio": 4.0,
        "require_equal_sensing_samples": True,
        "require_equal_report_payload_bytes": True,
    }:
        raise ValueError("Örebro pilot gate changed")
    if value.get("work") != {
        "sensing": "all_27_nodes_sample_continuously_including_baseline_equal_across_arms",
        "reporting": "selected_nodes_times_four_payload_bytes_per_block",
        "compute": (
            "all_27_nodes_maintain_local_feature_state_plus_selection_proxy_"
            "not_measured_energy_or_latency"
        ),
    }:
        raise ValueError("Örebro work semantics changed")
    boundaries = value.get("boundaries", {})
    if boundaries.get("test_experiments_opened") is not False or not boundaries.get(
        "consumed_development_validation"
    ) or boundaries.get("active_sensing_reduction_claim") is not False:
        raise ValueError("Örebro evaluation boundary changed")
    if value.get("output_json") != (
        "outputs/p1r_orebro/orebro_native_event_feature_pilot_v1.json"
    ):
        raise ValueError("Örebro event-pilot output changed")
    return value


def load_orebro_event_pilot_config_text(text: str) -> dict[str, Any]:
    return validate_orebro_event_pilot_config(yaml.safe_load(text))


def load_orebro_event_pilot_config(path: str | Path) -> dict[str, Any]:
    return load_orebro_event_pilot_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "ARMS",
    "SCHEMA",
    "load_orebro_event_pilot_config",
    "load_orebro_event_pilot_config_text",
    "validate_orebro_event_pilot_config",
]

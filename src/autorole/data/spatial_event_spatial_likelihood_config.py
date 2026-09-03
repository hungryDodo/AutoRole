"""Validation for the bounded Freiburg spatial-likelihood root-cause matrix."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml


PHASES = tuple(range(8))
FIT_SEEDS = (202609281, 202609289, 202609303)
TUNE_SEEDS = (202609361, 202609369, 202609377, 202609389, 202609397)
CELLS = (
    ("native_full", "fixed_k_4", 4),
    ("native_full", "fixed_fraction_20pct", 8),
    ("geometry_farthest_half", "fixed_k_4", 4),
)
ARMS = (
    "direct_current_exact_topk",
    "topk_weighted_centroid",
    "topk_weighted_medoid",
    "topk_gaussian_template",
    "topk_rank_pure_d2",
    "topk_rank_native_d2",
    "topk_rank_native_node_bias_d2",
    "privileged_current_center",
)
FITTED_ARMS = ARMS[4:7]


def validate_spatial_likelihood_config(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("spatial-likelihood config must be a mapping")
    config = dict(value)
    required = (
        "parents", "data_semantics", "paired_matrix", "mechanisms", "information_cut",
        "gate", "root_cause", "boundaries",
    )
    if (
        config.get("schema") != "autorole.spatial-event-spatial-likelihood-train.v1"
        or config.get("task_id") != "freiburg-current-score-spatial-likelihood-train-v1"
        or any(not isinstance(config.get(name), Mapping) for name in required)
    ):
        raise ValueError("spatial-likelihood schema, task, or sections changed")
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
        for name, row in config["parents"].items() if isinstance(row, Mapping)
    }
    if actual_parents != expected_parents:
        raise ValueError("spatial-likelihood parent identity changed")
    data = config["data_semantics"]
    if (
        data.get("source") != "freiburg_weather"
        or data.get("channel") != "Ta_deg_C"
        or data.get("outer_split") != "train_only"
        or data.get("contiguous_calibration_fraction") != {"numerator": 4, "denominator": 5}
        or int(data.get("likelihood_fit_rows", 0)) != 512
        or tuple(data.get("likelihood_fit_event_seeds", ())) != FIT_SEEDS
        or tuple(data.get("likelihood_fit_phase_offsets", ())) != PHASES
        or tuple(data.get("tune_event_seeds", ())) != TUNE_SEEDS
        or tuple(data.get("tune_phase_offsets", ())) != PHASES
        or set(FIT_SEEDS) & set(TUNE_SEEDS)
        or data.get("fit_and_tune_event_seeds_disjoint") is not True
        or int(data.get("validation_rows_used", -1)) != 0
        or int(data.get("test_rows_used", -1)) != 0
    ):
        raise ValueError("spatial-likelihood data boundary changed")
    matrix = config["paired_matrix"]
    cells = tuple(
        (row.get("density"), row.get("budget_id"), int(row.get("expected_k", 0)))
        for row in matrix.get("cells", ()) if isinstance(row, Mapping)
    )
    if (
        int(matrix.get("cadence_steps", 0)) != 8
        or cells != CELLS
        or matrix.get("information_payload")
        != "current_thresholded_exact_topk_node_and_one_byte_score"
        or int(matrix.get("expected_case_groups", 0)) != 120
        or int(matrix.get("expected_arm_rows", 0)) != 960
    ):
        raise ValueError("spatial-likelihood paired matrix changed")
    mechanisms = config["mechanisms"]
    if (
        tuple(mechanisms.get("arms", ())) != ARMS
        or tuple(mechanisms.get("train_fitted", ())) != FITTED_ARMS
        or mechanisms.get("reference") != ARMS[0]
        or mechanisms.get("gaussian_sigma") != "task_event_sigma"
        or mechanisms.get("rank_ties") != "average"
        or int(mechanisms.get("minimum_observed_entries", 0)) != 2
    ):
        raise ValueError("spatial-likelihood mechanism roster changed")
    gate = config["gate"]
    if (
        float(gate.get("minimum_mean_task_gain", -1.0)) != 0.10
        or int(gate.get("minimum_positive_phase_count", 0)) != 6
        or int(gate.get("phase_count", 0)) != 8
        or int(gate.get("minimum_positive_seed_count", 0)) != 4
        or int(gate.get("seed_count", 0)) != 5
        or int(gate.get("minimum_positive_cell_count", 0)) != 3
        or int(gate.get("cell_count", 0)) != 3
        or gate.get("require_complete_paired_denominators") is not True
    ):
        raise ValueError("spatial-likelihood gate changed")
    boundaries = config["boundaries"]
    if (
        boundaries.get("exploratory_train_only") is not True
        or boundaries.get("analytic_shared_summary_no_transport_execution") is not True
        or boundaries.get("validation_or_test_used") is not False
        or boundaries.get("admission_or_work_claim") is not False
        or config.get("output_json")
        != "outputs/p1r_spatial/spatial_event_spatial_likelihood_train_v1.json"
    ):
        raise ValueError("spatial-likelihood evidence boundary changed")
    return config


def load_spatial_likelihood_config_text(text: str) -> dict[str, Any]:
    return validate_spatial_likelihood_config(yaml.safe_load(text))


def load_spatial_likelihood_config(path: str | Path) -> dict[str, Any]:
    return load_spatial_likelihood_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "ARMS", "CELLS", "FIT_SEEDS", "FITTED_ARMS", "PHASES", "TUNE_SEEDS",
    "load_spatial_likelihood_config", "load_spatial_likelihood_config_text",
    "validate_spatial_likelihood_config",
]

"""Frozen boundary for the final Örebro contention root-cause controls."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml


SCHEMA = "autorole.orebro-release-contention-root-cause-completion.v1"
EXPECTED_MAPPING_SHA256 = {
    "2": "b1567800989036490404e272531d2365703f391fc7cfd87a89efe21d72fcf6d8",
    "3": "86e1b9a227a47ede8bd4b14b0d6c59a8cdcc70c10318c9bd559e06875434b68d",
    "4": "2480e27480290c088908f28d7172f95d7d91137bf64bce34bf3c026999081bf9",
}


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return dict(value)


def _sha(value: object, label: str, *, length: int = 64) -> str:
    if not isinstance(value, str) or len(value) != length:
        raise ValueError(f"{label} must be a lowercase hex digest")
    try:
        decoded = bytes.fromhex(value)
    except ValueError as error:
        raise ValueError(f"{label} must be a lowercase hex digest") from error
    if decoded.hex() != value:
        raise ValueError(f"{label} must be a lowercase hex digest")
    return value


def load_contention_completion_config_text(text: str) -> dict[str, Any]:
    config = _mapping(yaml.safe_load(text), "contention completion config")
    if config.get("schema") != SCHEMA or config.get("task_id") != (
        "orebro_release_contention_root_cause_completion_v1"
    ):
        raise ValueError("wrong Örebro contention completion identity")
    parent = _mapping(config.get("parent"), "parent")
    expected_parent = {
        "diagnostic_config": "configs/tasks/orebro_release_contention_prior_art_diagnostic.yaml",
        "diagnostic_result": "outputs/p1r_orebro/orebro_release_contention_prior_art_diagnostic_v1.json",
        "execution_commit": "750187755c23323e330c676893da614910dd1232",
        "detector_config": "configs/tasks/orebro_release_detection_root_cause.yaml",
        "frozen_reference": "frozen_nominal_grid_k4_phase1",
    }
    for key, expected in expected_parent.items():
        if parent.get(key) != expected:
            raise ValueError(f"contention completion parent {key} changed")
    _sha(parent.get("diagnostic_config_sha256"), "diagnostic config SHA")
    _sha(parent.get("diagnostic_result_sha256"), "diagnostic result SHA")
    _sha(parent.get("detector_config_sha256"), "detector config SHA")
    config["parent"] = parent

    split = _mapping(config.get("split"), "split")
    if split != {
        "fit_experiments": [1, 2, 3, 6, 8],
        "primary_consumed_experiments": [1, 2, 3, 4, 5, 6, 7, 8, 10],
        "data_quality_stress_experiments": [9],
        "monitoring_start_blocks": [10, 12, 14, 16, 18],
        "all_source_experiments_are_consumed": True,
    }:
        raise ValueError("contention completion split changed")
    config["split"] = split

    controls = _mapping(config.get("new_controls"), "new controls")
    colors = _mapping(controls.get("train_first_crossing_coloring"), "co-alarm coloring")
    if colors != {
        "color_counts": [2, 3, 4],
        "mapping_sha256": EXPECTED_MAPPING_SHA256,
        "uses_only_fit_first_crossings": True,
    }:
        raise ValueError("contention completion co-alarm controls changed")
    priority = _mapping(controls.get("train_priority_sift"), "priority Sift")
    if priority != {
        "priority": "descending_fit_first_crossing_frequency_then_mean_delay_then_node_id",
        "prefix_sizes": [
            {"value": 4, "basis": "matched_static_reporter_budget"},
            {"value": 7, "basis": "maximum_fit_first_crossing_contender_count"},
        ],
        "tail_window_slots": 8,
        "tail_alpha": 0.8,
        "maximum_tail_rounds_per_block": 8,
        "prefix_nodes_have_unique_slots": True,
        "tail_nodes_use_literal_sift_only_if_no_prefix_node_reports": True,
    }:
        raise ValueError("contention completion priority-Sift controls changed")
    config["new_controls"] = controls

    evaluation = _mapping(config.get("evaluation"), "evaluation")
    if evaluation != {
        "same_parent_detector_threshold_task_and_transport": True,
        "exact_pairing_with_all_parent_arms": True,
        "preserve_parent_rows_by_reference_not_duplication": True,
        "stress_experiment_used_for_decision": False,
        "whole_arm_pareto_fields": [
            "mean_decision_loss_s",
            "false_alarm_rate",
            "miss_rate",
            "attempted_payload_bytes",
            "total_tx_frame_bytes",
            "total_listen_slots",
            "maximum_completion_latency_us",
        ],
    }:
        raise ValueError("contention completion evaluation changed")
    decision = _mapping(config.get("decision"), "decision")
    if decision != {
        "close_nominal_grid_if_any_nearest_control_dominates": True,
        "otherwise_close_fixed_coloring_as_primary_route_after_nearest_control_completion": True,
        "carry_strongest_whole_controls_to_repeated_event_or_fault_task": True,
        "do_not_claim_all_mac_research_is_exhausted": True,
    }:
        raise ValueError("contention completion decision changed")
    research = config.get("research_basis")
    if not isinstance(research, list) or [item.get("url") for item in research] != [
        "https://doi.org/10.1504/IJSNET.2012.047719",
        "https://doi.org/10.1155/2010/169132",
        "https://publications.csail.mit.edu/lcs/pubs/pdf/MIT-LCS-TR-894.pdf",
    ]:
        raise ValueError("contention completion research basis changed")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    if boundaries != {
        "post_test_consumed_data_diagnostic": True,
        "no_new_fresh_or_confirmatory_claim": True,
        "analytic_single_hop_transport_only": True,
        "nominal_geometry_not_radio_or_interference_topology": True,
        "measured_energy_latency_or_hardware_claim": False,
        "learner_role_simulator_firmware_or_deployment_claim": False,
    }:
        raise ValueError("contention completion boundaries changed")
    if config.get("output_json") != (
        "outputs/p1r_orebro/orebro_release_contention_root_cause_completion_v1.json"
    ):
        raise ValueError("contention completion output changed")
    return config


def load_contention_completion_config(path: str | Path) -> dict[str, Any]:
    return load_contention_completion_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "EXPECTED_MAPPING_SHA256",
    "SCHEMA",
    "load_contention_completion_config",
    "load_contention_completion_config_text",
]

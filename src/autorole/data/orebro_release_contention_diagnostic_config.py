"""Configuration boundary for the post-test Örebro contention diagnostic."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml


SCHEMA = "autorole.orebro-release-contention-prior-art-diagnostic.v1"
KINDS = {
    "frozen_grid",
    "compact_unique",
    "train_frequency_unique",
    "restart_backoff",
    "binary_query_tree",
    "retained_uniform_one_shot",
    "retained_score_tier_unique",
    "fixed_static",
}
EXPECTED_IDENTITIES = (
    "frozen_nominal_grid_k4_phase1",
    "compact_unique_node_id_w27",
    "train_frequency_unique_w27",
    "sift_literal_w32_alpha0.8_r8",
    "sift_public_n27_w16_r8",
    "uniform_restart_w16_r8",
    "public_id_binary_query_tree",
    "retained_uniform_one_shot_w8",
    "retained_score_tier_unique_w162",
    "fixed_train_static_k4",
)
EXPECTED_SEEDS = (
    1301, 1409, 1511, 1601, 1709, 1801, 1901, 2003,
    2111, 2203, 2309, 2411, 2503, 2609, 2707, 2801,
)
EXPECTED_RAW_AXES = (
    "attempted_payload_bytes",
    "delivered_payload_bytes",
    "alarm_tx_frame_bytes",
    "sink_rx_frame_bytes",
    "feedback_tx_frame_bytes",
    "feedback_rx_frame_bytes",
    "ack_tx_frame_bytes",
    "ack_rx_frame_bytes",
    "peer_overhear_rx_frame_bytes",
    "sink_listen_slots",
    "sensor_listen_slots",
    "collision_slots",
    "collided_tx_attempts",
    "completion_latency_us",
)


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return dict(value)


def _integer_list(value: object, label: str) -> list[int]:
    if not isinstance(value, list) or not value or any(
        not isinstance(item, int) or isinstance(item, bool) for item in value
    ):
        raise ValueError(f"{label} must be a nonempty integer list")
    return list(value)


def _positive_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _sha(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    try:
        decoded = bytes.fromhex(value)
    except ValueError as error:
        raise ValueError(f"{label} must be a lowercase SHA-256") from error
    if decoded.hex() != value:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _validate_parent(value: object) -> dict[str, Any]:
    parent = _mapping(value, "parent")
    expected_paths = {
        "confirmation_config": "configs/tasks/orebro_release_spatial_contention_confirmation.yaml",
        "confirmation_result": "outputs/p1r_orebro/orebro_release_spatial_contention_test_confirmation_v1.json",
        "spatial_config": "configs/tasks/orebro_release_spatial_contention.yaml",
        "detector_config": "configs/tasks/orebro_release_detection_root_cause.yaml",
    }
    for key, expected in expected_paths.items():
        if parent.get(key) != expected:
            raise ValueError(f"contention diagnostic {key} changed")
        _sha(parent.get(f"{key}_sha256"), f"parent.{key}_sha256")
    if parent.get("detector") != "population_variance:b0:causal_exponential_trend:p0.5":
        raise ValueError("contention diagnostic detector changed")
    if not isinstance(parent.get("candidate_threshold"), (int, float)):
        raise ValueError("contention diagnostic candidate threshold changed")
    if _integer_list(parent.get("static_nodes"), "parent.static_nodes") != [0, 1, 2, 10]:
        raise ValueError("contention diagnostic static nodes changed")
    if not isinstance(parent.get("static_threshold"), (int, float)):
        raise ValueError("contention diagnostic static threshold changed")
    return parent


def _validate_split(value: object) -> dict[str, Any]:
    split = _mapping(value, "split")
    if _integer_list(split.get("primary_consumed_experiments"), "primary experiments") != [
        1, 2, 3, 4, 5, 6, 7, 8, 10
    ]:
        raise ValueError("contention diagnostic primary experiment roster changed")
    if _integer_list(split.get("data_quality_stress_experiments"), "stress experiments") != [9]:
        raise ValueError("contention diagnostic stress roster changed")
    if _integer_list(split.get("monitoring_start_blocks"), "monitoring starts") != [10, 12, 14, 16, 18]:
        raise ValueError("contention diagnostic monitoring starts changed")
    if split.get("all_source_experiments_are_consumed") is not True or split.get(
        "no_fresh_or_confirmatory_claim"
    ) is not True:
        raise ValueError("contention diagnostic consumed-data boundary changed")
    return split


def _validate_transport(value: object) -> dict[str, Any]:
    transport = _mapping(value, "transport")
    expected = {
        "model": "analytic_single_hop_mutual_overhearing",
        "alarm_payload_bytes": 1,
        "alarm_frame_bytes": 8,
        "feedback_frame_bytes": 4,
        "ack_frame_bytes": 4,
        "slot_duration_us": 500,
        "phy_rate_bits_per_second": 1_000_000,
        "tx_0dbm_current_mA": 4.8,
        "rx_current_mA": 4.6,
        "supply_voltage_V": 3.0,
        "measured_radio_energy_or_latency": False,
    }
    if transport != expected:
        raise ValueError("contention diagnostic transport contract changed")
    return transport


def _validate_mechanisms(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) != len(EXPECTED_IDENTITIES):
        raise ValueError("contention diagnostic mechanism roster changed")
    mechanisms = [_mapping(item, "mechanism") for item in value]
    if tuple(item.get("identity") for item in mechanisms) != EXPECTED_IDENTITIES:
        raise ValueError("contention diagnostic mechanism order changed")
    if any(item.get("kind") not in KINDS for item in mechanisms):
        raise ValueError("contention diagnostic mechanism kind changed")
    for item in mechanisms:
        if "window_slots" in item:
            _positive_int(item["window_slots"], f"{item['identity']}.window_slots")
        if item["kind"] == "frozen_grid":
            if item.get("color_count") != 4 or len(
                _integer_list(item.get("node_colors"), "frozen grid colors")
            ) != 27:
                raise ValueError("contention diagnostic frozen grid changed")
        elif item["kind"] == "train_frequency_unique":
            if _integer_list(item.get("fitting_experiments"), "priority fit experiments") != [
                1, 2, 3, 6, 8
            ]:
                raise ValueError("contention diagnostic priority fitting roster changed")
        elif item["kind"] == "restart_backoff":
            if item.get("distribution") not in {"uniform", "sift_increasing_geometric"}:
                raise ValueError("contention diagnostic backoff distribution changed")
            _positive_int(item.get("maximum_rounds_per_block"), "maximum rounds")
            if item["distribution"] == "sift_increasing_geometric":
                alpha = item.get("alpha")
                if not isinstance(alpha, (int, float)) or not 0.0 < float(alpha) < 1.0:
                    raise ValueError("contention diagnostic Sift alpha changed")
        elif item["kind"] == "binary_query_tree" and item.get("identifier_bits") != 5:
            raise ValueError("contention diagnostic query-tree bits changed")
    expected = (
        {
            "identity": "frozen_nominal_grid_k4_phase1",
            "kind": "frozen_grid",
            "color_count": 4,
            "node_colors": [
                3, 0, 1, 0, 1, 2, 1, 2, 3, 0, 1, 2, 1, 2,
                3, 2, 3, 0, 1, 2, 3, 2, 3, 0, 3, 0, 1,
            ],
        },
        {"identity": "compact_unique_node_id_w27", "kind": "compact_unique", "window_slots": 27},
        {
            "identity": "train_frequency_unique_w27",
            "kind": "train_frequency_unique",
            "window_slots": 27,
            "fitting_experiments": [1, 2, 3, 6, 8],
        },
        {
            "identity": "sift_literal_w32_alpha0.8_r8",
            "kind": "restart_backoff",
            "distribution": "sift_increasing_geometric",
            "window_slots": 32,
            "alpha": 0.8,
            "maximum_rounds_per_block": 8,
        },
        {
            "identity": "sift_public_n27_w16_r8",
            "kind": "restart_backoff",
            "distribution": "sift_increasing_geometric",
            "window_slots": 16,
            "alpha": 0.8027415617602307,
            "alpha_rule": "node_count_power_minus_one_over_window_minus_one",
            "maximum_rounds_per_block": 8,
        },
        {
            "identity": "uniform_restart_w16_r8",
            "kind": "restart_backoff",
            "distribution": "uniform",
            "window_slots": 16,
            "maximum_rounds_per_block": 8,
        },
        {
            "identity": "public_id_binary_query_tree",
            "kind": "binary_query_tree",
            "identifier_bits": 5,
        },
        {
            "identity": "retained_uniform_one_shot_w8",
            "kind": "retained_uniform_one_shot",
            "window_slots": 8,
        },
        {
            "identity": "retained_score_tier_unique_w162",
            "kind": "retained_score_tier_unique",
            "window_slots": 162,
        },
        {"identity": "fixed_train_static_k4", "kind": "fixed_static", "window_slots": 4},
    )
    if tuple(mechanisms) != expected:
        raise ValueError("contention diagnostic mechanism parameters changed")
    return mechanisms


def load_orebro_contention_diagnostic_config_text(text: str) -> dict[str, Any]:
    value = yaml.safe_load(text)
    config = _mapping(value, "contention diagnostic config")
    if config.get("schema") != SCHEMA or config.get("task_id") != "orebro_release_contention_prior_art_diagnostic_v1":
        raise ValueError("wrong Örebro contention diagnostic identity")
    config["parent"] = _validate_parent(config.get("parent"))
    config["split"] = _validate_split(config.get("split"))
    seeds = _integer_list(config.get("network_seeds"), "network seeds")
    if tuple(seeds) != EXPECTED_SEEDS:
        raise ValueError("contention diagnostic network seed roster changed")
    config["transport"] = _validate_transport(config.get("transport"))
    config["mechanisms"] = _validate_mechanisms(config.get("mechanisms"))
    evaluation = _mapping(config.get("evaluation"), "evaluation")
    if evaluation.get("task_loss_censor_s") != 1230.0 or evaluation.get("release_block") != 20:
        raise ValueError("contention diagnostic evaluator changed")
    if evaluation.get("report_whole_arm_rows") is not True:
        raise ValueError("contention diagnostic whole-arm reporting changed")
    if tuple(evaluation.get("raw_axes", ())) != EXPECTED_RAW_AXES or evaluation.get(
        "comparisons"
    ) != [
        "componentwise_task_and_work_dominance",
        "task_resource_pareto_frontier",
        "symbolic_tx_byte_to_listen_slot_break_even",
    ]:
        raise ValueError("contention diagnostic evaluation axes changed")
    decision = _mapping(config.get("decision"), "decision")
    if decision != {
        "diagnostic_only": True,
        "close_fixed_grid_if_established_control_spans_or_dominates_frontier": True,
        "otherwise_require_new_source_or_evaluation_boundary_before_positive_claim": True,
    }:
        raise ValueError("contention diagnostic decision boundary changed")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    if boundaries != {
        "test_experiments_already_consumed": True,
        "result_is_route_diagnostic_not_confirmation": True,
        "nominal_grid_is_not_measured_radio_or_interference_topology": True,
        "binary_query_requires_collision_feedback_not_yet_hardware_validated": True,
        "datasheet_current_is_only_a_transparent_proxy": True,
        "no_active_sensing_role_learner_simulator_firmware_hardware_or_deployment_claim": True,
    }:
        raise ValueError("contention diagnostic scientific boundaries changed")
    research = config.get("research_basis")
    if not isinstance(research, list) or [item.get("url") for item in research] != [
        "https://publications.csail.mit.edu/lcs/pubs/pdf/MIT-LCS-TR-894.pdf",
        "https://doi.org/10.1109/TIT.1979.1056093",
        "https://doi.org/10.1155/2011/195685",
        "https://doi.org/10.1109/INSS.2009.5409961",
    ]:
        raise ValueError("contention diagnostic research basis changed")
    if config.get("output_json") != "outputs/p1r_orebro/orebro_release_contention_prior_art_diagnostic_v1.json":
        raise ValueError("contention diagnostic output changed")
    return config


def load_orebro_contention_diagnostic_config(path: str | Path) -> dict[str, Any]:
    return load_orebro_contention_diagnostic_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "EXPECTED_IDENTITIES",
    "SCHEMA",
    "load_orebro_contention_diagnostic_config",
    "load_orebro_contention_diagnostic_config_text",
]

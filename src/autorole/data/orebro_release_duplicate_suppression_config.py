"""Configuration boundary for the Örebro duplicate-alarm suppression pilot."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml


SCHEMA = "autorole.orebro-release-duplicate-suppression.v1"
EXPECTED_PARENT = {
    "config": "configs/tasks/orebro_release_detection_root_cause.yaml",
    "config_sha256": "21ff3249e7c25ed69175650c107cdaf3b1e5e7a1ab7615e285ad6e0cd8a448c8",
    "raw_result": "outputs/p1r_orebro/orebro_release_detection_root_cause_v1.json",
    "raw_result_sha256": "ba9dc02fdce22aa333a0d736a14c6010274aed8845687e969dc234b06197ed10",
    "selected_detector": "population_variance:b0:causal_exponential_trend:p0.5",
    "candidate_threshold": 22.304833672017555,
    "static_nodes": [0, 1, 2, 10],
    "static_threshold": 4.886728040790781,
    "round_robin_threshold": 19.44525598588744,
}


def _exact(value: Mapping[str, Any], field: str, expected: object) -> None:
    if value.get(field) != expected:
        raise ValueError(f"Örebro suppression {field} changed")


def validate_orebro_release_suppression_config(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("invalid Örebro suppression schema")
    _exact(value, "task_id", "orebro_native_release_duplicate_suppression_v1")
    _exact(value, "parent", EXPECTED_PARENT)
    _exact(value, "split", {
        "train_experiments": [1, 2, 3, 6, 8],
        "data_quality_stress_experiments": [9],
        "consumed_validation_experiments": [5, 7],
        "unopened_test_experiments": [4, 10],
    })
    _exact(value, "transport", {
        "model": "analytic_single_hop_mutual_overhearing",
        "model_is_measured_radio_or_energy": False,
        "alarm_payload_bytes": 1,
        "alarm_frame_bytes": 8,
        "ack_frame_bytes": 4,
        "slot_duration_us": 500,
        "shared_contention_window_slots": [4, 8],
        "train_network_seeds": [101, 211, 307, 401],
        "validation_network_seeds": [503, 607, 709, 811],
        "keyed_draw": "sha256_case_block_node_seed",
    })
    _exact(value, "mechanisms", {
        "weighted_backoff_exponents": [0.0, 0.25, 0.5],
        "weighted_backoff_mapping": (
            "floor_window_times_one_minus_u_power_inverse_score_ratio_power"
        ),
        "weighted_backoff_collision": (
            "same_slot_packets_are_lost_without_same_block_retry"
        ),
        "weighted_backoff_stop": (
            "first_unique_slot_alarm_is_acked_and_later_listening_nodes_cancel"
        ),
        "unique_priority_ratio_edges_descending": [64.0, 16.0, 8.0, 4.0, 2.0, 1.0],
        "unique_priority_tie_break": "fixed_node_id_subslot",
        "score_censor_multiplier_candidates": [
            1.0, 1.25, 1.5, 1.75, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0,
        ],
        "score_censor_selection": (
            "no_false_or_miss_and_payload_not_above_train_static_then_minimum_loss"
        ),
        "controls": [
            "unsuppressed_all_node_unique_slots",
            "fixed_train_static_unique_slots",
            "deterministic_round_robin_unique_slots",
        ],
    })
    _exact(value, "selection", {
        "backoff_uses_train_only": True,
        "backoff_order": [
            "mean_decision_loss_s", "false_alarm_rate", "miss_rate", "tx_frame_bytes",
            "sensor_listen_slots", "identity",
        ],
        "validation_reports_selected_backoff_only": True,
    })
    _exact(value, "gate", {
        "minimum_mean_task_gain_vs_fixed_static": 0.15,
        "minimum_positive_validation_experiments": 2,
        "false_alarm_rate_not_above_reference": True,
        "miss_rate_not_above_reference": True,
        "attempted_payload_bytes_not_above_reference": True,
        "maximum_alarm_transport_latency_us_not_above_reference": True,
        "strict_transport_axes_not_above_reference": [
            "tx_frame_bytes", "sink_rx_frame_bytes", "ack_tx_frame_bytes",
            "ack_rx_frame_bytes", "peer_overhear_rx_frame_bytes", "sink_listen_slots",
            "sensor_listen_slots",
        ],
        "task_payload_and_transport_gates_reported_separately": True,
    })
    research = value.get("research_basis")
    if not isinstance(research, list) or len(research) != 4 or any(
        set(row) != {"url", "consequence"} for row in research
    ):
        raise ValueError("Örebro suppression research basis changed")
    _exact(value, "boundaries", {
        "consumed_development_validation": True,
        "test_experiments_opened": False,
        "data_quality_stress_used_for_selection_or_gate": False,
        "single_hop_mutual_overhearing_is_analytic_assumption": True,
        "no_active_sensing_role_learner_simulator_firmware_hardware_or_energy_claim": True,
    })
    _exact(value, "output_json", "outputs/p1r_orebro/orebro_release_duplicate_suppression_v1.json")
    if set(value) != {
        "schema", "task_id", "parent", "split", "transport", "mechanisms",
        "selection", "gate", "research_basis", "boundaries", "output_json",
    }:
        raise ValueError("Örebro suppression config has unexpected fields")
    return value


def load_orebro_release_suppression_config_text(text: str) -> dict[str, Any]:
    return validate_orebro_release_suppression_config(yaml.safe_load(text))


def load_orebro_release_suppression_config(path: str | Path) -> dict[str, Any]:
    return load_orebro_release_suppression_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "SCHEMA",
    "load_orebro_release_suppression_config",
    "load_orebro_release_suppression_config_text",
    "validate_orebro_release_suppression_config",
]

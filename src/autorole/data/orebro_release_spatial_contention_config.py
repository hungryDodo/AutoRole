"""Frozen configuration boundary for the Örebro spatial-contention pilot."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml


SCHEMA = "autorole.orebro-release-spatial-contention.v1"


def _exact(value: Mapping[str, Any], field: str, expected: object) -> None:
    if value.get(field) != expected:
        raise ValueError(f"Örebro spatial contention {field} changed")


def validate_orebro_release_spatial_contention_config(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("invalid Örebro spatial-contention schema")
    _exact(value, "task_id", "orebro_native_release_spatial_contention_v1")
    _exact(value, "parent", {
        "config": "configs/tasks/orebro_release_duplicate_suppression.yaml",
        "config_sha256": "34aaa0781a8a2eb63bd9dbed42e1431f46d07facd64eb1dfb71c3523e41214a4",
        "raw_result": "outputs/p1r_orebro/orebro_release_duplicate_suppression_v1.json",
        "raw_result_sha256": "6395fc3c43abeb7aba9a853a7a9ceb4547a31edf9671dca506e5455ad50c5ad8",
        "detector_config": "configs/tasks/orebro_release_detection_root_cause.yaml",
        "detector_config_sha256": "21ff3249e7c25ed69175650c107cdaf3b1e5e7a1ab7615e285ad6e0cd8a448c8",
        "selected_detector": "population_variance:b0:causal_exponential_trend:p0.5",
        "candidate_threshold": 22.304833672017555,
        "static_nodes": [0, 1, 2, 10],
        "static_threshold": 4.886728040790781,
        "round_robin_threshold": 19.44525598588744,
    })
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
        "phy_rate_bits_per_second": 1_000_000,
        "slot_duration_us": 500,
        "train_network_seeds": [101, 211, 307, 401],
        "validation_network_seeds": [503, 607, 709, 811],
    })
    _exact(value, "mechanisms", {
        "nominal_grid_color_counts": [2, 3, 4],
        "nominal_grid_mapping": "manhattan_index_sum_modulo_color_count",
        "nominal_grid_slot_phases": "all_cyclic_offsets",
        "public_hash_color_counts": [2, 4, 8],
        "public_hash_mapping": "sha256_node_id_first_u64_modulo_color_count",
        "train_cocrossing_color_counts": [2, 3, 4],
        "train_cocrossing_mapping": (
            "first_crossing_weighted_degree_order_greedy_minimum_same_color_pair_weight"
        ),
        "train_cocrossing_uses_only_train_detector_crossings": True,
        "slot_order": "ascending_color",
        "collision": "same_color_packets_are_lost_without_same_block_retry",
        "stop": (
            "first_singleton_color_alarm_is_acked_and_later_listening_nodes_cancel"
        ),
        "retained_controls": [
            "weighted_backoff:w8:p0:m1",
            "unique_priority_timer:w162:p0:m1",
            "fixed_train_static_unique_slots:w4:p0:m1",
        ],
    })
    _exact(value, "selection", {
        "family": "nominal_grid",
        "train_only": True,
        "order": [
            "mean_decision_loss_s", "false_alarm_rate", "miss_rate",
            "attempted_payload_bytes", "datasheet_radio_charge_nC",
            "maximum_alarm_transport_latency_us", "identity",
        ],
        "post_consumed_validation_development": True,
    })
    _exact(value, "resource_proxy", {
        "source_url": (
            "https://docs.nordicsemi.com/r/bundle/ps_nrf52840/page/"
            "keyfeatures_html5.html"
        ),
        "source_kind": "official_nrf52840_product_specification_typical_current",
        "tx_0dbm_current_mA": 4.8,
        "rx_current_mA": 4.6,
        "supply_voltage_V": 3.0,
        "formula": (
            "tx_current_times_data_and_ack_airtime_plus_rx_current_times_"
            "listen_windows_and_ack_airtime"
        ),
        "sink_and_peer_frame_reception_already_inside_listen_windows": True,
        "measured_application_energy": False,
        "whole_system_energy": False,
    })
    _exact(value, "project_measurement_audit", {
        "inspected_evidence_ids": [
            "autorole_structured_role_power_ppk2_hil_v3",
            "autorole_structured_role_matched_power_ppk2_hil_v4",
            "node3-g-qat-operator-energy-kernel-screen-20260810",
        ],
        "protocol_matched_radio_capture_found": False,
        "reason": (
            "retained_ppk2_results_explicitly_exclude_radio_and_operator_capture_"
            "measures_no_radio_airtime"
        ),
    })
    _exact(value, "gate", {
        "minimum_mean_task_gain_vs_fixed_static": 0.15,
        "minimum_positive_validation_experiments": 2,
        "false_alarm_rate_not_above_reference": True,
        "miss_rate_not_above_reference": True,
        "attempted_payload_bytes_not_above_reference": True,
        "maximum_alarm_transport_latency_us_not_above_reference": True,
        "datasheet_radio_charge_not_above_reference": True,
        "selected_color_count_all_cyclic_phases_must_pass": True,
        "separately_reported_non_gating_axes": [
            "tx_frame_bytes", "sink_rx_frame_bytes", "ack_tx_frame_bytes",
            "ack_rx_frame_bytes", "peer_overhear_rx_frame_bytes",
            "sink_listen_slots", "sensor_listen_slots",
        ],
        "exploratory_promotion_is_not_system_admission": True,
    })
    research = value.get("research_basis")
    if not isinstance(research, list) or len(research) != 3 or any(
        not isinstance(row, dict) or set(row) != {"url", "consequence"}
        for row in research
    ):
        raise ValueError("Örebro spatial-contention research basis changed")
    _exact(value, "boundaries", {
        "consumed_development_validation": True,
        "test_experiments_opened": False,
        "data_quality_stress_used_for_selection_or_gate": False,
        "nominal_grid_is_not_measured_radio_topology": True,
        "datasheet_proxy_is_not_measured_energy": True,
        "no_active_sensing_role_learner_simulator_firmware_hardware_or_deployment_claim": True,
    })
    _exact(
        value,
        "output_json",
        "outputs/p1r_orebro/orebro_release_spatial_contention_v1.json",
    )
    expected = {
        "schema", "task_id", "parent", "split", "transport", "mechanisms",
        "selection", "resource_proxy", "project_measurement_audit", "gate",
        "research_basis", "boundaries", "output_json",
    }
    if set(value) != expected:
        raise ValueError("Örebro spatial-contention config has unexpected fields")
    return value


def load_orebro_release_spatial_contention_config_text(text: str) -> dict[str, Any]:
    return validate_orebro_release_spatial_contention_config(yaml.safe_load(text))


def load_orebro_release_spatial_contention_config(path: str | Path) -> dict[str, Any]:
    return load_orebro_release_spatial_contention_config_text(
        Path(path).read_text(encoding="utf-8")
    )


__all__ = [
    "SCHEMA",
    "load_orebro_release_spatial_contention_config",
    "load_orebro_release_spatial_contention_config_text",
    "validate_orebro_release_spatial_contention_config",
]

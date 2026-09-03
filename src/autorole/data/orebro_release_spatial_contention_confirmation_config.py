"""Frozen held-condition confirmation boundary for Örebro spatial slot reuse."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


SCHEMA = "autorole.orebro-release-spatial-contention-confirmation.v1"


def _exact(value: dict[str, Any], field: str, expected: object) -> None:
    if value.get(field) != expected:
        raise ValueError(f"Örebro spatial confirmation {field} changed")


def validate_orebro_spatial_confirmation_config(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("invalid Örebro spatial confirmation schema")
    _exact(value, "task_id", "orebro_native_release_spatial_contention_confirmation_v1")
    _exact(value, "parent", {
        "config": "configs/tasks/orebro_release_spatial_contention.yaml",
        "config_sha256": "a440925d5531c70423f312f734326bba8aba3f391382b2bc27ecd48eb6194c29",
        "raw_result": "outputs/p1r_orebro/orebro_release_spatial_contention_v1.json",
        "raw_result_sha256": "fe22f2fbeb7bc5221c72cb0ed83a94326acbf38ab4f8c19aa7482633d7eda71f",
        "execution_commit": "92455da0abee6b310346b4a36df4aeed9563304e",
        "detector_config": "configs/tasks/orebro_release_detection_root_cause.yaml",
        "detector_config_sha256": "21ff3249e7c25ed69175650c107cdaf3b1e5e7a1ab7615e285ad6e0cd8a448c8",
    })
    _exact(value, "frozen_candidate", {
        "identity": "nominal_grid_color:k4:p1:e600b63228a8",
        "interpretation": "event_conditioned_nominal_sensing_grid_slot_reuse",
        "color_count": 4,
        "slot_phase": 1,
        "mapping_sha256": "e600b63228a883b1f7b401f4621cb3c3d43ea70413f52aaeb5fad7fbe80ae50f",
        "node_colors": [
            3, 0, 1, 0, 1, 2, 1, 2, 3, 0, 1, 2, 1, 2,
            3, 2, 3, 0, 1, 2, 3, 2, 3, 0, 3, 0, 1,
        ],
    })
    _exact(value, "confirmation", {
        "test_experiments": [4, 10],
        "monitoring_start_blocks": [10, 12, 14, 16, 18],
        "test_network_seeds": [907, 1009, 1103, 1201],
        "no_refit_selection_or_threshold_change": True,
        "all_rows_and_failures_retained": True,
    })
    _exact(value, "controls", [
        "fixed_train_static_unique_slots:w4:p0:m1",
        "unique_priority_timer:w162:p0:m1",
        "weighted_backoff:w8:p0:m1",
        "public_hash_color:k4:p0:5a36a44f57d6",
    ])
    _exact(value, "primary_reference", "unique_priority_timer:w162:p0:m1")
    _exact(value, "coverage_reference", "fixed_train_static_unique_slots:w4:p0:m1")
    _exact(value, "gate", {
        "candidate_task_not_worse_than_unique_timer_overall_and_each_experiment": True,
        "candidate_false_alarm_and_miss_not_above_unique_timer": True,
        "candidate_payload_not_above_unique_timer": True,
        "candidate_maximum_latency_below_unique_timer": True,
        "candidate_datasheet_charge_below_unique_timer": True,
        "candidate_componentwise_proxy_dominates_unique_timer": True,
        "minimum_task_gain_vs_static": 0.15,
        "minimum_positive_experiments_vs_static": 2,
        "candidate_false_alarm_and_miss_not_above_static": True,
        "candidate_payload_not_above_static": True,
    })
    _exact(value, "resource_sensitivity", {
        "method": "positive_coefficient_componentwise_dominance",
        "compared_components": [
            "tx_frame_bytes", "ack_tx_frame_bytes", "ack_rx_frame_bytes",
            "total_listen_slots",
        ],
        "interpretation": (
            "if every coefficient is nonincreasing and one is lower, charge is lower "
            "for any shared positive TX_current_RX_current_PHY_rate_slot_duration_and_supply_voltage"
        ),
        "measured_energy_claim": False,
    })
    research = value.get("research_basis")
    expected_urls = [
        "https://doi.org/10.1109/TMC.2009.59",
        "https://doi.org/10.1016/j.pmcj.2009.04.003",
        "https://doi.org/10.1016/j.tcs.2014.05.016",
    ]
    if not isinstance(research, list) or [row.get("url") for row in research] != expected_urls:
        raise ValueError("Örebro spatial confirmation research basis changed")
    if any(not isinstance(row, dict) or set(row) != {"url", "consequence"} for row in research):
        raise ValueError("Örebro spatial confirmation research row changed")
    _exact(value, "boundaries", {
        "held_condition_test_evidence_after_execution": True,
        "globally_fresh_source_claim": False,
        "nominal_grid_is_measured_interference_or_radio_graph": False,
        "collision_free_schedule_guarantee": False,
        "analytic_single_hop_transport_only": True,
        "datasheet_proxy_is_measured_energy": False,
        "active_sensing_role_learner_simulator_firmware_hardware_or_deployment": False,
    })
    _exact(
        value,
        "output_json",
        "outputs/p1r_orebro/orebro_release_spatial_contention_test_confirmation_v1.json",
    )
    expected = {
        "schema", "task_id", "parent", "frozen_candidate", "confirmation",
        "controls", "primary_reference", "coverage_reference", "gate",
        "resource_sensitivity", "research_basis", "boundaries", "output_json",
    }
    if set(value) != expected:
        raise ValueError("Örebro spatial confirmation config has unexpected fields")
    return value


def load_orebro_spatial_confirmation_config_text(text: str) -> dict[str, Any]:
    return validate_orebro_spatial_confirmation_config(yaml.safe_load(text))


def load_orebro_spatial_confirmation_config(path: str | Path) -> dict[str, Any]:
    return load_orebro_spatial_confirmation_config_text(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "SCHEMA",
    "load_orebro_spatial_confirmation_config",
    "load_orebro_spatial_confirmation_config_text",
    "validate_orebro_spatial_confirmation_config",
]

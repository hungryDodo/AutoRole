"""Strict config parser for the Orebro release-semantics audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from autorole.data.orebro_3dsen import ARCHIVE_SHA256, RELEASE_END_S, RELEASE_START_S
from autorole.data.orebro_release_semantics_audit import SCHEMA


def validate_orebro_release_semantics_audit_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("Orebro release-semantics schema changed")
    if value.get("source") != {
        "dataset": "orebro_3dsen",
        "archive_sha256": ARCHIVE_SHA256,
        "source_commit": "d5a55a0fc5e77b95456fbb7be62bc8154508dbee",
        "rights": "GNU GPL-3.0",
    }:
        raise ValueError("Orebro release-semantics source identity changed")
    if value.get("split") != {
        "train_experiments": [1, 2, 3, 6, 8, 9],
        "consumed_validation_experiments": [5, 7],
        "unopened_test_experiments": [4, 10],
    }:
        raise ValueError("Orebro release-semantics split changed")
    if value.get("protocol") != {
        "baseline_start_s": 0.0,
        "release_start_s": RELEASE_START_S,
        "release_end_s": RELEASE_END_S,
        "author_full_paper_semantics": "10_minute_baseline_then_90_minute_release",
        "conflicting_conference_semantics": (
            "15_minute_baseline_retained_as_source_caveat"
        ),
    }:
        raise ValueError("Orebro release protocol changed")
    if value.get("quality_rule") != {
        "name": "pre_release_network_value_hold",
        "exact_constant_run_minimum_s": 60.0,
        "minimum_flagged_node_fraction": 0.5,
        "final_baseline_window_s": 60.0,
        "maximum_network_change_rate": 0.1,
        "outcome_blind_semantics": "uses_only_samples_strictly_before_release_start",
    }:
        raise ValueError("Orebro release quality rule changed")
    if value.get("corroboration") != {
        "boundary_window_s": 2.0,
        "concentration_jump_ppm": 0.1,
        "environment_channels": [
            "temperature_deg_c", "humidity_percent", "wind_speed_m_s"
        ],
        "boundary_metrics_do_not_determine_quality_flag": True,
    }:
        raise ValueError("Orebro corroboration metrics changed")
    if value.get("decision") != {
        "flagged_experiments_remain_in_evidence": True,
        "flagged_experiments_excluded_from_primary_continuous_onset_fit": True,
        "flagged_experiments_retained_as_data_quality_stress_cases": True,
        "exclusion_is_exploratory_not_confirmatory": True,
    }:
        raise ValueError("Orebro release decision boundary changed")
    boundaries = value.get("boundaries")
    if boundaries != {
        "consumed_development_validation": True,
        "test_experiments_opened": False,
        "no_detector_or_reporting_policy_evaluated": True,
        "no_learner_simulator_firmware_or_hardware": True,
    }:
        raise ValueError("Orebro release-semantics boundary changed")
    if value.get("output_json") != (
        "outputs/p1r_orebro/orebro_release_semantics_audit_v1.json"
    ):
        raise ValueError("Orebro release-semantics output changed")
    return value


def load_orebro_release_semantics_audit_config_text(text: str) -> dict[str, Any]:
    return validate_orebro_release_semantics_audit_config(yaml.safe_load(text))


def load_orebro_release_semantics_audit_config(path: str | Path) -> dict[str, Any]:
    return load_orebro_release_semantics_audit_config_text(
        Path(path).read_text(encoding="utf-8")
    )


__all__ = [
    "load_orebro_release_semantics_audit_config",
    "load_orebro_release_semantics_audit_config_text",
    "validate_orebro_release_semantics_audit_config",
]

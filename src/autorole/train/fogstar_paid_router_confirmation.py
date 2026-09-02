"""Frozen held-subject confirmation for the FoG-STAR local-value bidder."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from autorole.data.fog_star import FIT_SUBJECTS, TEST_SUBJECTS, TUNE_SUBJECTS
from autorole.train.fogstar_event_features import FogStarWindows
from autorole.train.fogstar_paid_router import run_fogstar_paid_router


SCHEMA = "autorole.fogstar-paid-router-test-confirmation.v1"
PARENT_CONFIG_SHA256 = "bdebb338cb0f60ac1baa5a6acee035070dce17e19acc080a989eb7adf98561e5"
PARENT_RESULT_SHA256 = "b2e7036a95b79a6126780b57fdb5ba77ad21b557fc0d21cbd2845918f84124d8"
RICH_SHA256 = "153dc07b10b8cd1cc93417a2b2db208952d567f82fff049edff07bdd940cea8e"
RISK_SHA256 = "d6980d45197a043b8c46b9fb6c24e3de8ce0f2dcbeeade11d89dddcfb3e8fdea"


def _validate_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("FoG-STAR confirmation schema changed")
    if set(value) != {
        "schema", "task_id", "purpose", "parent", "source", "split", "method",
        "evaluation", "boundaries", "decision", "output_json",
    } or not isinstance(value.get("purpose"), str):
        raise ValueError("FoG-STAR confirmation document changed")
    if value.get("task_id") != "fogstar-paid-local-bid-frozen-test-confirmation-v1":
        raise ValueError("FoG-STAR confirmation identity changed")
    if value.get("parent") != {
        "config_path": "configs/tasks/fogstar_paid_router_pilot.yaml",
        "config_sha256": PARENT_CONFIG_SHA256,
        "result_path": "outputs/p1r_fogstar/fogstar_paid_router_pilot_v3.json",
        "result_sha256": PARENT_RESULT_SHA256,
        "rich_parameter_sha256": RICH_SHA256,
        "local_risk_parameter_sha256": RISK_SHA256,
        "tune_subject_balanced_brier": 0.03647058673349363,
        "tune_reference_brier": 0.05052345199307991,
    }:
        raise ValueError("FoG-STAR confirmation parent changed")
    if value.get("source") != {
        "dataset_id": "fog_star",
        "sensor_file": "_downloads/sensor_data.csv",
        "sensor_sha256": "888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477",
        "expected_rows": 329027,
        "nodes": ["ankleL", "ankleR", "back", "wrist"],
    }:
        raise ValueError("FoG-STAR confirmation source changed")
    if value.get("split") != {
        "commitment_sha256": "bf4984337959e6e1710d136cbf4d5d53bb8a22a2667b2d70da81610529e8fd2f",
        "fit_subjects": list(FIT_SUBJECTS),
        "consumed_tune_subjects": list(TUNE_SUBJECTS),
        "test_subjects": list(TEST_SUBJECTS),
        "fit_artifacts_recomputed_from_fit_only": True,
        "tune_refit_or_selection": False,
        "test_outcomes_decoded_before_this_run": False,
        "reset_unit": ["subjectID", "sessionID", "taskID", "timestamp_gap"],
    }:
        raise ValueError("FoG-STAR confirmation split changed")
    if value.get("method") != {
        "identity": "exact_parent_shared_rich_plus_shared_local_risk_uint8_bid",
        "information": "own_current_causal_7_5Hz_summary_plus_public_placement_bias",
        "coordinator_input": "four_uint8_bids_plus_availability_bits",
        "all_nodes_sense_identically": True,
        "rich_nodes_per_window": 1,
        "bid_bytes_per_node_window": 1,
        "model_or_threshold_retuning": False,
    }:
        raise ValueError("FoG-STAR confirmation method changed")
    if value.get("evaluation") != {
        "primary_metric": "subject_balanced_brier_all_test_windows",
        "whole_reference": "post_outcome_strongest_entire_fixed_or_schedule_control",
        "reference_is_conservative_not_a_deployable_selector": True,
        "minimum_relative_brier_gain": 0.10,
        "minimum_subject_wins": 5,
        "require_positive_paired_subject_bootstrap_interval": True,
        "maximum_macro_error_increase": 0.02,
        "maximum_onset_delay_increase_seconds": 0.50,
        "maximum_false_alarms_per_non_fog_minute_increase": 0.10,
        "require_exact_analytic_work_match": True,
        "failed_confirmation_is_terminal_for_this_frozen_direct_method": True,
    }:
        raise ValueError("FoG-STAR confirmation evaluation changed")
    boundaries = value.get("boundaries")
    if not isinstance(boundaries, dict) or not all(isinstance(x, bool) for x in boundaries.values()):
        raise ValueError("FoG-STAR confirmation boundaries changed")
    if boundaries != {
        "test_outcomes_are_decoded_once_by_actual_runner": True,
        "no_tune_refit": True,
        "no_hyperparameter_or_model_family_change": True,
        "all_test_windows_and_subjects_retained": True,
        "global_direct_and_outcome_oracle_admission_eligible": False,
        "work_is_analytic_not_measured_energy_or_latency": True,
        "native_missingness_is_phone_link_not_peer_radio": True,
        "clinical_claim": False,
        "role_claim": False,
        "sensing_savings_claim": False,
        "spatial_deployment_claim": False,
        "firmware_or_hardware_used": False,
    }:
        raise ValueError("FoG-STAR confirmation boundaries changed")
    if value.get("decision") != {
        "if_passed": "promote_direct_value_compression_to_non_padded_work_frontier",
        "if_failed": "reject_frozen_fogstar_direct_value_bid_and_audit_runtime_route",
    }:
        raise ValueError("FoG-STAR confirmation decision changed")
    if value.get("output_json") != (
        "outputs/p1r_fogstar/fogstar_paid_router_test_confirmation_v1.json"
    ):
        raise ValueError("FoG-STAR confirmation output changed")
    return value


def load_confirmation_config_text(text: str) -> dict[str, Any]:
    return _validate_config(yaml.safe_load(text))


def load_confirmation_config(path: str | Path) -> dict[str, Any]:
    return load_confirmation_config_text(Path(path).read_text(encoding="utf-8"))


def _take(windows: FogStarWindows, rows: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field in fields(FogStarWindows):
        value = getattr(windows, field.name)
        result[field.name] = value if field.name == "discarded_short_segments" else value[rows]
    return result


def combine_fit_test_windows(
    development: FogStarWindows, test: FogStarWindows,
) -> FogStarWindows:
    fit_rows = np.flatnonzero(np.isin(development.subjects, FIT_SUBJECTS))
    if (
        set(np.unique(development.subjects)) != set(FIT_SUBJECTS + TUNE_SUBJECTS)
        or set(np.unique(test.subjects)) != set(TEST_SUBJECTS)
        or len(fit_rows) == 0 or len(test.labels) == 0
    ):
        raise ValueError("FoG-STAR confirmation windows do not match the frozen roster")
    left, right = _take(development, fit_rows), _take(test, np.arange(len(test.labels)))
    offset = int(np.max(left["segment_ids"])) + 1
    right["segment_ids"] = right["segment_ids"] + offset
    combined: dict[str, Any] = {}
    for field in fields(FogStarWindows):
        if field.name == "discarded_short_segments":
            combined[field.name] = int(left[field.name]) + int(right[field.name])
        else:
            combined[field.name] = np.concatenate((left[field.name], right[field.name]), axis=0)
    return FogStarWindows(**combined)


def _parent_scientific_payload(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: item for key, item in value.items()
        if key not in {"config", "config_file_sha256", "provenance"}
    }


def reproduce_frozen_parent(
    development: FogStarWindows,
    parent_config: Mapping[str, Any],
    parent_result: Mapping[str, Any],
) -> dict[str, Any]:
    reproduced = run_fogstar_paid_router(development, parent_config)
    if reproduced != _parent_scientific_payload(parent_result):
        raise RuntimeError("FoG-STAR parent result did not reproduce before test scoring")
    models = reproduced["models"]
    if (
        models["rich_parameter_sha256"] != RICH_SHA256
        or models["local_risk_parameter_sha256"] != RISK_SHA256
    ):
        raise RuntimeError("FoG-STAR frozen fit artifacts changed")
    return reproduced


def run_frozen_confirmation(
    development: FogStarWindows,
    test: FogStarWindows,
    parent_config: Mapping[str, Any],
    parent_result: Mapping[str, Any],
    config: Mapping[str, Any],
    *, parent_reproduction: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _validate_config(dict(config))
    reproduced = (
        reproduce_frozen_parent(development, parent_config, parent_result)
        if parent_reproduction is None else dict(parent_reproduction)
    )
    if (
        reproduced != _parent_scientific_payload(parent_result)
        or reproduced["models"]["rich_parameter_sha256"] != RICH_SHA256
        or reproduced["models"]["local_risk_parameter_sha256"] != RISK_SHA256
    ):
        raise RuntimeError("FoG-STAR supplied parent reproduction changed")
    combined = combine_fit_test_windows(development, test)
    evaluated = run_fogstar_paid_router(
        combined, parent_config,
        evaluation_subjects=TEST_SUBJECTS,
        evaluation_name="test",
        minimum_subject_wins=int(config["evaluation"]["minimum_subject_wins"]),
        test_outcomes_opened=True,
    )
    if (
        evaluated["models"]["rich_parameter_sha256"] != RICH_SHA256
        or evaluated["models"]["local_risk_parameter_sha256"] != RISK_SHA256
        or set(row["subject"] for row in next(
            arm for arm in evaluated["arms"] if arm["arm"] == "paid_local_bid_router"
        )["per_subject"]) != set(TEST_SUBJECTS)
    ):
        raise RuntimeError("FoG-STAR confirmation artifact or denominator changed")
    gate = evaluated["gate"]
    checks = {
        "minimum_brier_gain": gate["relative_brier_gain"]
        >= config["evaluation"]["minimum_relative_brier_gain"],
        "minimum_subject_wins": gate["subject_wins"]
        >= config["evaluation"]["minimum_subject_wins"],
        "positive_paired_interval": gate["relative_gain_interval_95"][0] > 0.0,
        "macro_error": gate["secondary_nonregression"]["macro_error"],
        "onset_delay": gate["secondary_nonregression"]["onset_delay"],
        "false_alarm_rate": gate["secondary_nonregression"]["false_alarm_rate"],
        "exact_analytic_work": gate["work_exactly_matched"],
    }
    passed = all(checks.values())
    return {
        "schema": "autorole.fogstar-paid-router-test-confirmation-result.v1",
        "decision": (
            "PROMOTE_DIRECT_VALUE_COMPRESSION_TO_NON_PADDED_WORK_FRONTIER"
            if passed else "REJECT_FROZEN_FOGSTAR_DIRECT_VALUE_BID"
        ),
        "parent_reproduction": {
            "exact": True,
            "rich_parameter_sha256": RICH_SHA256,
            "local_risk_parameter_sha256": RISK_SHA256,
            "tune_subject_balanced_brier": config["parent"]["tune_subject_balanced_brier"],
            "tune_reference_brier": config["parent"]["tune_reference_brier"],
        },
        "confirmation_gate": {"passed": passed, "checks": checks},
        "test_evaluation": evaluated,
        "boundaries": {
            **config["boundaries"],
            "test_outcomes_decoded": True,
            "tune_outcomes_used_for_fit_or_selection": False,
        },
    }


__all__ = [
    "combine_fit_test_windows", "load_confirmation_config",
    "load_confirmation_config_text", "reproduce_frozen_parent",
    "run_frozen_confirmation",
]

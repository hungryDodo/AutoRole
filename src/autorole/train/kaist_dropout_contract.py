"""Frozen contract lifecycle for the KAIST persistent-dropout gate."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Mapping

import yaml

from autorole.data.types import load_sensor_graph
from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.checkpoints import processed_fingerprint
from autorole.train.kaist_dropout_gate import (
    FAIL_ACTION,
    PASS_ACTION,
    KaistDropoutConfig,
    describe_kaist_dropout_gate,
    run_kaist_dropout_gate,
)
from autorole.utils.provenance import file_evidence


SCHEMA = "autorole.kaist-persistent-dropout-gate"
PURPOSE = "frozen_kaist_persistent_dropout_contract"


def _expect(section: Mapping, expected: Mapping, name: str) -> None:
    for key, value in expected.items():
        if section.get(key) != value:
            raise ValueError(f"KAIST dropout contract drifted at {name}.{key}")


def _resolve_config(contract: Mapping) -> KaistDropoutConfig:
    if contract.get("schema") != SCHEMA or contract.get("version") != 1:
        raise ValueError("unsupported KAIST dropout contract schema")
    if contract.get("exploratory") is not True or contract.get("paper_eligible") is not False:
        raise ValueError("KAIST dropout contract must remain exploratory")
    sections = {
        name: contract.get(name)
        for name in ("source", "task", "model", "validation", "budget", "gate", "outputs")
    }
    if not all(isinstance(value, Mapping) for value in sections.values()):
        raise ValueError("KAIST dropout contract has incomplete sections")
    _expect(
        sections["source"],
        {
            "processed": "data/processed/official/kaist_vibration_features",
            "fingerprint": "22e58ac28771ee8a8475c7f5fb148decadf5a05ea78958b1b22f9a58e7933347",
            "expected_shape": [27000, 4, 8],
            "node_ids": ["Point1", "Point2", "Point3", "Point4"],
            "channel_names": [
                "rms_g", "peak_abs_g", "crest_factor", "kurtosis",
                "zero_crossing_rate", "spectral_centroid_nyquist",
                "low_band_energy_ratio", "high_band_energy_ratio",
            ],
            "split_strategy": "complete_file_torque_holdout_0_train_2_val_4_test",
            "split_sizes": {"train": 9000, "val": 9000, "test": 9000},
            "groups_per_split": 15,
            "steps_per_group": 600,
            "train_torque_nm": 0,
            "validation_torque_nm": 2,
            "test_policy": "never_index_4Nm_test_for_design_fit_selection_or_gate",
        },
        "source",
    )
    _expect(
        sections["task"],
        {
            "contract": "persistent_target_sensor_observation_dropout_reconstruction",
            "fault_scope": "target_sensor_observation_only_target_compute_and_radio_remain_alive",
            "target_control": "target_announces_identity_and_outage_onset_reporters_track_age_locally",
            "target_history_steps": 16,
            "burst_steps": 32,
            "burst_starts": [32, 176, 320, 464],
            "target_rotation": "(sorted_file_rank_plus_burst_rank)_mod_4",
            "reporter_count_k": 2,
            "candidate_reporters_per_target": 3,
            "graph_used_in_scoring": False,
            "physical_claim": "four_synchronous_native_measurement_points_without_registered_geometry",
        },
        "task",
    )
    _expect(
        sections["model"],
        {
            "family": "shared_linear_ridge_decoder_and_shared_local_bidder",
            "decoder_features": "fixed_target_prehistory_selected_current_reporter_slots_pair_mask_target_id_outage_age",
            "local_features": "fixed_target_prehistory_target_id_outage_age_multi_horizon",
            "bidder_features": "own_latest_16_steps_target_id_outage_age",
            "bidder_target": "log1p_mean_squared_error_of_pair_excluding_bidder",
            "decoder_subset_weighting": "all_three_k2_pairs_equal",
            "group_crossfit_folds": 5,
            "group_crossfit_assignment": "sorted_train_group_rank_mod_5",
            "decoder_ridge": 0.001,
            "local_ridge": 0.001,
            "bidder_ridge": 0.001,
            "intercept_regularized": False,
            "bidder_quantization": {
                "calibration": "train_prediction_p0.1_p99.9_to_q0.7_symmetric_0.95",
                "rounding": "half_away_from_zero",
                "dtype": "int8",
                "tie_break": "lower_reporter_index_first",
            },
        },
        "model",
    )
    _expect(
        sections["validation"],
        {
            "arms": [
                "local_fixed_history",
                "train_static_k2",
                "local_bid_k2",
                "noncausal_state_shuffle_control_k2",
                "target_aware_step_mse_oracle_k2",
            ],
            "primary_metric": "mean_of_eight_channel_rmse_on_train_normalized_values",
            "phase_metrics": {"onset": [1, 4], "interior": [5, 32]},
            "per_source_file_wins": True,
            "oracle": "validation_target_aware_min_per_step_mean_channel_squared_error_k2",
            "oracle_uses_validation_target": True,
            "oracle_deployable": False,
            "state_shuffle_offset_steps": 97,
            "state_shuffle_scope": "circular_within_same_source_file_bidder_history_only",
            "state_shuffle_noncausal": True,
            "state_shuffle_deployable": False,
        },
        "validation",
    )
    _expect(
        sections["budget"],
        {
            "static_and_dynamic_bid_forwards_per_step": 3,
            "q7_bid_scalars_per_step": 3,
            "reporter_payload_feature_scalars_per_step": 16,
            "reporter_payload_encoding": "train_normalized_float_gate_only",
            "decoder_forwards_per_step": 1,
            "target_request_control_fields_per_burst": 2,
            "equal_budget_scope": "logical_forward_scalar_and_common_control_counts",
            "static_ignores_bid_ranking_but_pays_identical_logical_budget": True,
        },
        "budget",
    )
    _expect(
        sections["gate"],
        {
            "min_static_relative_gain_over_local": 0.05,
            "min_local_bid_relative_gain_over_static": 0.05,
            "min_local_bid_source_file_wins": 10,
            "required_validation_source_files": 15,
            "onset_and_interior_must_not_worsen": True,
            "min_pair_difference_from_static_fraction": 0.20,
            "max_state_shuffle_retained_gain_fraction": 0.50,
            "on_pass": PASS_ACTION,
            "on_failure": FAIL_ACTION,
        },
        "gate",
    )
    config = KaistDropoutConfig(
        history_steps=int(sections["task"]["target_history_steps"]),
        burst_steps=int(sections["task"]["burst_steps"]),
        burst_starts=tuple(int(value) for value in sections["task"]["burst_starts"]),
        reporter_count=int(sections["task"]["reporter_count_k"]),
        crossfit_folds=int(sections["model"]["group_crossfit_folds"]),
        decoder_ridge=float(sections["model"]["decoder_ridge"]),
        local_ridge=float(sections["model"]["local_ridge"]),
        bidder_ridge=float(sections["model"]["bidder_ridge"]),
        shuffle_offset=int(sections["validation"]["state_shuffle_offset_steps"]),
        static_gain_min=float(sections["gate"]["min_static_relative_gain_over_local"]),
        local_bid_gain_min=float(sections["gate"]["min_local_bid_relative_gain_over_static"]),
        source_file_wins_min=int(sections["gate"]["min_local_bid_source_file_wins"]),
        expected_source_files=int(sections["gate"]["required_validation_source_files"]),
        pair_difference_min=float(sections["gate"]["min_pair_difference_from_static_fraction"]),
        shuffle_retained_gain_max=float(sections["gate"]["max_state_shuffle_retained_gain_fraction"]),
    )
    config.validate(nodes=4, channels=8, steps_per_group=600)
    return config


def load_kaist_dropout_contract(path: str | Path) -> tuple[dict, dict]:
    source = Path(path).resolve()
    contract = yaml.safe_load(source.read_bytes()) or {}
    if not isinstance(contract, Mapping):
        raise ValueError("KAIST dropout contract must be a mapping")
    config = _resolve_config(contract)
    evidence = {
        **file_evidence(source, purpose=PURPOSE),
        "contract_sha256": canonical_sha256(contract),
        "resolved_config": config,
    }
    return dict(contract), evidence


def kaist_dropout_plan(contract: Mapping, provenance: Mapping) -> dict:
    contract_path = Path(str(provenance["path"]))
    current = yaml.safe_load(contract_path.read_bytes()) or {}
    current_evidence = file_evidence(contract_path, purpose=PURPOSE)
    if (
        current != contract
        or current_evidence["sha256"] != provenance.get("sha256")
        or canonical_sha256(contract) != provenance.get("contract_sha256")
    ):
        raise ValueError("KAIST dropout contract changed after validation")
    config = _resolve_config(contract)
    if provenance.get("resolved_config") != config:
        raise ValueError("KAIST dropout resolved config changed after validation")
    source = contract["source"]
    processed = Path(str(source["processed"]))
    fingerprint = processed_fingerprint(processed)
    if fingerprint != source["fingerprint"]:
        raise ValueError("KAIST dropout source fingerprint changed")
    data = load_sensor_graph(processed, normalize=True)
    if list(data.x.shape) != source["expected_shape"]:
        raise ValueError("KAIST dropout source shape changed")
    if data.node_ids != source["node_ids"] or data.channel_names != source["channel_names"]:
        raise ValueError("KAIST dropout source tensor identity changed")
    if data.metadata.get("split_strategy") != source["split_strategy"]:
        raise ValueError("KAIST dropout split strategy changed")
    if data.split is None or {
        name: int(len(getattr(data.split, name))) for name in ("train", "val", "test")
    } != source["split_sizes"]:
        raise ValueError("KAIST dropout split sizes changed")
    if data.normalization is None or data.normalization.contract.get("fit_split") != "train_only":
        raise ValueError("KAIST dropout requires train-only normalization")
    description = describe_kaist_dropout_gate(data, config)
    report = Path(str(contract["outputs"]["report"]))
    allowed = (Path.cwd() / "runs" / "kaist_dynamicity" / "_exploratory").resolve()
    if report.is_absolute() or report.parts[:3] != (
        "runs", "kaist_dynamicity", "_exploratory"
    ):
        raise ValueError("KAIST dropout output must remain exploratory")
    resolved_report = (Path.cwd() / report).resolve()
    if not resolved_report.is_relative_to(allowed):
        raise ValueError("KAIST dropout output escapes its exploratory directory")
    return {
        "schema": "autorole.kaist-persistent-dropout-plan.v1",
        "contract": {
            **current_evidence,
            "contract_sha256": canonical_sha256(contract),
        },
        "source": {
            "processed": str(processed),
            "fingerprint": fingerprint,
            "shape": list(data.x.shape),
        },
        "config": asdict(config),
        "description": description,
        "output": str(report),
        "held_out_test_consulted": False,
    }


def execute_kaist_dropout_gate(contract: Mapping, provenance: Mapping) -> dict:
    plan = kaist_dropout_plan(contract, provenance)
    output = Path(plan["output"])
    if output.exists():
        raise ValueError("KAIST dropout gate refuses to overwrite an existing report")
    data = load_sensor_graph(plan["source"]["processed"], normalize=True)
    unbound = run_kaist_dropout_gate(data, _resolve_config(contract))
    if processed_fingerprint(plan["source"]["processed"]) != plan["source"]["fingerprint"]:
        raise ValueError("KAIST dropout source changed during execution")
    if unbound.get("schema") != "autorole.kaist-persistent-dropout-result.unbound.v1":
        raise ValueError("KAIST dropout core returned an unsupported evidence scope")
    unbound = dict(unbound)
    unbound.pop("unbound_outcome", None)
    result = {
        **plan,
        **unbound,
        "schema": "autorole.kaist-persistent-dropout-result.v1",
        "evidence_scope": "contract_and_processed_fingerprint_bound",
        "source_binding": {
            "processed": plan["source"]["processed"],
            "fingerprint": plan["source"]["fingerprint"],
            "contract_sha256": plan["contract"]["contract_sha256"],
        },
        "decision": PASS_ACTION if unbound["passed"] else FAIL_ACTION,
    }
    result["result_sha256"] = canonical_sha256(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    return result


__all__ = [
    "execute_kaist_dropout_gate",
    "kaist_dropout_plan",
    "load_kaist_dropout_contract",
]

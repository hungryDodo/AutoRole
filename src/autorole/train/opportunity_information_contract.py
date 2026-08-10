"""Frozen contract and write-free planning for the OPPORTUNITY information gate."""

from __future__ import annotations

from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Mapping

import yaml

from autorole.data.opportunity import (
    ACTOR_FEATURE_COLUMNS,
    ARCHIVE_NAME,
    ARCHIVE_SHA256,
    ARCHIVE_SIZE_BYTES,
    GATE_PHASE_SUBJECTS,
    LABEL_COLUMNS,
    NODE_IDS,
    opportunity_root,
)
from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.opportunity_information_gate import (
    FAIL_ACTION,
    PASS_ACTION,
    OpportunityInformationConfig,
)
from autorole.train.opportunity_information_model import (
    FEATURE_DIM,
    ML_BOTH_ARMS_CLASS_CODES,
    NODE_SUMMARY_DIM,
)
from autorole.utils.provenance import file_evidence, source_snapshot


SCHEMA = "autorole.opportunity-information-gate.v1"
PURPOSE = "frozen_opportunity_information_contract"
PREPARE_CONTRACT_SHA256 = "f93727bb64c3bca9a3af57e00415f8f7d34fd8ddcca998ea97765ea9c66e0471"
EXECUTE_CONTRACT_SHA256 = "9801b465686822548f710a855a1a5d95a5fc220912302b1f6102639751ea50bc"
TRAIN_SOURCE_PATHS = (
    "src/autorole/data/opportunity.py",
    "src/autorole/data/opportunity_validation.py",
    "src/autorole/data/types.py",
    "src/autorole/train/opportunity_information_model.py",
    "src/autorole/train/opportunity_information_prepare.py",
    "uv.lock",
)
RESULT_SOURCE_PATHS = (
    *TRAIN_SOURCE_PATHS,
    "src/autorole/train/opportunity_information_gate.py",
    "src/autorole/train/opportunity_information_contract.py",
    "src/autorole/train/opportunity_information_run.py",
    "scripts/run_opportunity_information_gate.py",
)


def _expect(section: object, expected: Mapping[str, object], name: str) -> Mapping:
    if not isinstance(section, Mapping):
        raise ValueError(f"OPPORTUNITY information contract section {name} is missing")
    for key, value in expected.items():
        if section.get(key) != value:
            raise ValueError(f"OPPORTUNITY information contract drifted at {name}.{key}")
    return section


def _resolve_config(contract: Mapping) -> OpportunityInformationConfig:
    if (
        contract.get("schema") != SCHEMA
        or contract.get("version") != 1
        or contract.get("exploratory") is not True
        or contract.get("paper_eligible") is not False
    ):
        raise ValueError("unsupported OPPORTUNITY information contract schema")
    binding = contract.get("train_binding")
    if not isinstance(binding, Mapping) or binding.get("state") not in {"pending", "frozen"}:
        raise ValueError("OPPORTUNITY train binding state is unsupported")
    expected_contract = (
        PREPARE_CONTRACT_SHA256
        if binding["state"] == "pending"
        else EXECUTE_CONTRACT_SHA256
    )
    if canonical_sha256(contract) != expected_contract:
        raise ValueError("OPPORTUNITY information contract differs from frozen v1")
    if binding["state"] == "pending":
        if binding != {
            "state": "pending",
            "prepared_contract_sha256": None,
            "artifact_sha256": None,
            "manifest_file_sha256": None,
        }:
            raise ValueError("OPPORTUNITY pending train binding changed")
    else:
        hashes = (
            binding.get("artifact_sha256"),
            binding.get("manifest_file_sha256"),
        )
        if (
            binding.get("prepared_contract_sha256") != PREPARE_CONTRACT_SHA256
            or any(
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
                for value in hashes
            )
        ):
            raise ValueError("OPPORTUNITY frozen train binding is invalid")
    source = _expect(
        contract.get("source"),
        {
            "dataset": "uci_opportunity_upper_body_imu",
            "archive_sha256": ARCHIVE_SHA256,
            "archive_size_bytes": ARCHIVE_SIZE_BYTES,
            "node_ids": list(NODE_IDS),
            "actor_columns_1_based": list(ACTOR_FEATURE_COLUMNS),
            "label_column_1_based": LABEL_COLUMNS["ML_Both_Arms"],
            "label_name": "ML_Both_Arms",
            "class_codes": list(ML_BOTH_ARMS_CLASS_CODES),
        },
        "source",
    )
    _expect(
        source.get("normalization"),
        {
            "method": "q7_robust_symmetric",
            "fit_split": "train_only_s1_s2",
            "absolute_percentile": 99.9,
            "q7_target": 0.95,
        },
        "source.normalization",
    )
    _expect(
        contract.get("split"),
        {
            "train_subjects": [1, 2],
            "validation_subjects": [3],
            "reserved_test_subjects": [4],
            "train_phase": "train_design",
            "execute_phase": "validation_execute",
            "held_out_test_consulted": False,
        },
        "split",
    )
    _expect(
        contract.get("window"),
        {
            "target_history_steps": 32,
            "dropout_steps": 64,
            "stride_steps": 64,
            "start_rule": "group_start_plus_history_then_nonoverlap",
            "label_rule": "majority_with_smallest_class_code_tie_break",
            "label_or_mask_filtering": "forbidden",
            "targets_per_window": 5,
            "output_timing": "after_complete_64_step_dropout_window",
        },
        "window",
    )
    _expect(
        contract.get("communication"),
        {
            "reporter_count_k": 2,
            "candidate_reporters_per_target": 4,
            "reporter_pairs_per_target": 6,
            "reporter_payload_scalars_per_window": 1664,
            "reporter_mask_bits_per_window": 1664,
            "retry_or_fallback": False,
            "pair_selection_granularity": "one_pair_per_target_per_window",
        },
        "communication",
    )
    _expect(
        contract.get("feature"),
        {
            "per_node_per_channel": [
                "observed_mean", "population_std", "last_observed", "observed_fraction"
            ],
            "per_node_summary_dim": NODE_SUMMARY_DIM,
            "target_history_dim": NODE_SUMMARY_DIM,
            "global_reporter_slots_dim": 5 * NODE_SUMMARY_DIM,
            "selected_mask_dim": 5,
            "target_one_hot_dim": 5,
            "total_dim": FEATURE_DIM,
        },
        "feature",
    )
    _expect(
        contract.get("model"),
        {
            "family": "shared_train_weighted_ridge",
            "output_dim": 18,
            "ridge_lambda": 0.001,
            "dtype": "float64",
            "class_weight": "N_div_18nc",
            "final_and_oof_scoring_class_weight_scope": (
                "all_s1_s2_train_frozen_before_validation"
            ),
            "oof_fit_class_weight_scope": "fold_fit_groups_only_no_held_labels",
            "training_arms": ["local", "all_six_exact_k2_pairs"],
            "oof_folds": ["ADL1", "ADL2", "ADL3", "ADL4", "ADL5", "Drill"],
            "oof_fit_excludes_same_run_name_from_both_train_subjects": True,
            "static_selection": "target_conditional_train_oof_group_macro_loss",
        },
        "model",
    )
    _expect(
        contract.get("metric"),
        {
            "primary": "train_class_weighted_onehot_mse",
            "aggregation": "equal_macro_over_30_validation_run_target_groups",
            "reference": "minimum_aggregate_of_local_train_static_round_robin",
        },
        "metric",
    )
    _expect(
        contract.get("null_control"),
        {
            "kind": "run_local_circular_window_label_shift",
            "seed": 71,
            "replicates": 256,
            "shifts_nonzero": True,
            "same_shift_shared_across_five_targets_of_each_run": True,
            "percentile_method": "numpy_linear",
        },
        "null_control",
    )
    gate = _expect(
        contract.get("gate"),
        {
            "min_oracle_relative_gain": 0.10,
            "min_strict_group_wins": 24,
            "expected_groups": 30,
            "min_adjacent_pair_change_fraction": 0.20,
            "min_true_gain_minus_null_p95": 0.05,
            "require_all_groups_finite_nonempty": True,
            "require_validation_labels_in_train_support": True,
        },
        "gate",
    )
    if contract.get("on_pass") != PASS_ACTION or contract.get("on_failure") != FAIL_ACTION:
        raise ValueError("OPPORTUNITY information decision actions changed")
    config = OpportunityInformationConfig(
        ridge=float(contract["model"]["ridge_lambda"]),
        null_seed=int(contract["null_control"]["seed"]),
        null_replicates=int(contract["null_control"]["replicates"]),
        min_oracle_relative_gain=float(gate["min_oracle_relative_gain"]),
        min_strict_group_wins=int(gate["min_strict_group_wins"]),
        expected_groups=int(gate["expected_groups"]),
        min_pair_change_fraction=float(gate["min_adjacent_pair_change_fraction"]),
        min_gain_above_null_p95=float(gate["min_true_gain_minus_null_p95"]),
    )
    config.validate()
    return config


def load_opportunity_information_contract(path: str | Path) -> tuple[dict, dict]:
    source = Path(path).resolve()
    contract = yaml.safe_load(source.read_bytes()) or {}
    if not isinstance(contract, Mapping):
        raise ValueError("OPPORTUNITY information contract must be a mapping")
    config = _resolve_config(contract)
    evidence = {
        **file_evidence(source, purpose=PURPOSE),
        "contract_sha256": canonical_sha256(contract),
        "resolved_config": config,
    }
    return dict(contract), evidence


def _output_paths(contract: Mapping, repository: Path) -> dict[str, str]:
    outputs = contract.get("output")
    if not isinstance(outputs, Mapping):
        raise ValueError("OPPORTUNITY information outputs are missing")
    allowed = (repository / "runs" / "opportunity" / "_exploratory").resolve()
    result = {}
    for key in ("train_artifact", "train_manifest", "result"):
        path = Path(str(outputs.get(key, "")))
        resolved = (repository / path).resolve()
        if path.is_absolute() or not resolved.is_relative_to(allowed):
            raise ValueError("OPPORTUNITY information output escapes exploratory directory")
        result[key] = str(path)
    if len(set(result.values())) != 3:
        raise ValueError("OPPORTUNITY information outputs must be distinct")
    return result


def opportunity_information_plan(contract: Mapping, provenance: Mapping) -> dict:
    repository = Path(__file__).resolve().parents[3]
    contract_path = Path(str(provenance.get("path", "")))
    current = yaml.safe_load(contract_path.read_bytes()) or {}
    current_evidence = file_evidence(contract_path, purpose=PURPOSE)
    if (
        current != contract
        or current_evidence["sha256"] != provenance.get("sha256")
        or canonical_sha256(contract) != provenance.get("contract_sha256")
    ):
        raise ValueError("OPPORTUNITY information contract changed after validation")
    config = _resolve_config(contract)
    if provenance.get("resolved_config") != config:
        raise ValueError("OPPORTUNITY information resolved config changed after validation")
    archive = opportunity_root() / "_downloads" / ARCHIVE_NAME
    archive_evidence = file_evidence(archive, purpose="official_opportunity_archive")
    if (
        archive_evidence["sha256"] != ARCHIVE_SHA256
        or archive_evidence["size_bytes"] != ARCHIVE_SIZE_BYTES
    ):
        raise ValueError("OPPORTUNITY official archive identity changed")
    return {
        "schema": "autorole.opportunity-information-plan.v1",
        "contract": {
            **current_evidence,
            "contract_sha256": canonical_sha256(contract),
        },
        "config": asdict(config),
        "archive": archive_evidence,
        "train_source_snapshot": source_snapshot(repository, TRAIN_SOURCE_PATHS),
        "result_source_snapshot": source_snapshot(repository, RESULT_SOURCE_PATHS),
        "numeric_runtime": {"numpy_version": version("numpy")},
        "authorized_subjects": {
            phase: list(subjects) for phase, subjects in GATE_PHASE_SUBJECTS.items()
        },
        "train_binding": dict(contract["train_binding"]),
        "held_out_test_consulted": False,
        "outputs": _output_paths(contract, repository),
    }


__all__ = [
    "EXECUTE_CONTRACT_SHA256",
    "PREPARE_CONTRACT_SHA256",
    "RESULT_SOURCE_PATHS",
    "TRAIN_SOURCE_PATHS",
    "load_opportunity_information_contract",
    "opportunity_information_plan",
]

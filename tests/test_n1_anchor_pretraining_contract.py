"""Tests for the data-free N1 cross-dataset pretraining design contract."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

import autorole.experiment.n1_anchor_pretraining_contract as n1
from autorole.experiment.n1_anchor_pretraining_contract import (
    CONFIG_PATH,
    EXPECTED_CONFIG_RAW_SHA256,
    EXPECTED_CONFIG_SEMANTIC_SHA256,
    build_n1_anchor_pretraining_contract,
    load_n1_anchor_pretraining_config,
    validate_n1_anchor_pretraining_contract,
)


def _contract() -> dict:
    return build_n1_anchor_pretraining_contract()


def _resigned(document: dict) -> tuple[bytes, str, str]:
    raw = (json.dumps(document, indent=2) + "\n").encode()
    semantic = sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return raw, sha256(raw).hexdigest(), semantic


def test_frozen_n1_contract_has_three_anchors_and_exact_n0_roster() -> None:
    contract = _contract()

    assert contract["config_raw_sha256"] == EXPECTED_CONFIG_RAW_SHA256
    assert contract["config_semantic_sha256"] == EXPECTED_CONFIG_SEMANTIC_SHA256
    assert contract["execution"]["execute_authorized"] is False
    assert contract["execution"]["data_access"] == "forbidden_pending_approved_child"
    assert [anchor["dataset_id"] for anchor in contract["anchors"]] == [
        "uci_hydraulic_ps1", "indoor_fire", "intel_lab",
    ]
    assert contract["anchors"][0]["dataset_specific"]["raw_adapter"] == (
        "uci_ps1_to_ps6_six_native_pressure_adapter"
    )
    expected_virtual_semantics = (
        "registered_seeded_static_virtual_policy_graph_not_physical_or_native_geometry"
    )
    assert contract["anchors"][0]["static_graph"]["graph_semantics"] == expected_virtual_semantics
    assert contract["anchors"][1]["static_graph"]["graph_semantics"] == expected_virtual_semantics
    assert all(anchor["manifest_status"].endswith("pending_approved_child") for anchor in contract["anchors"])
    assert contract["implementation_blockers"] == {
        "current_pretrain_cli": "single_dataset_default_adam_not_authorized_for_n1",
        "current_checkpoint_lineage": "same_data_fingerprint_and_split_only_not_cross_dataset_inheritance",
        "current_processed_normalization": "legacy_train_only_not_q7_aware_outer_fold_contract",
        "dataset_specific_adapters": "no_implemented_dataset_specific_1_5_4_dimensional_adapters",
        "anchor_task_heads": "no_implemented_three_dataset_specific_anchor_heads",
        "joint_runner": "no_joint_three_dataset_group_balanced_adamw_runner",
        "received_context_objective": "not_implemented_current_same_time_ground_truth_aggregation_is_invalid",
        "indoor_fire_provenance": "missing_groups_by_time_and_full_window_binding_not_paper_eligible",
        "intel_lab_provenance": "missing_group_reset_manifest",
        "intel_lab_masker": "full_temporal_block_masker_is_computationally_unsuitable_requires_streaming_optimization",
        "required_child_capabilities": [
            "dataset_specific_1_5_4_dimensional_adapters",
            "three_dataset_specific_anchor_heads",
            "balanced_three_dataset_shared_core_adamw_runner",
            "causal_received_context_objective_from_prior_delivered_messages",
            "cross_dataset_parent_lineage",
            "fold_local_q7_aware_normalization_manifests",
            "indoor_groups_by_time_full_window_source_split_graph_manifests",
            "intel_group_reset_source_split_graph_manifest",
            "streaming_intel_temporal_block_masker",
        ],
    }
    assert contract["implementation_blockers"]["dataset_specific_adapters"] == (
        "no_implemented_dataset_specific_1_5_4_dimensional_adapters"
    )
    assert contract["implementation_blockers"]["received_context_objective"] == (
        "not_implemented_current_same_time_ground_truth_aggregation_is_invalid"
    )
    assert [candidate["id"] for candidate in contract["n0_candidates"]] == [
        "gru_mlp_micro", "gru_mlp_small", "gru_mlp_base", "gru_mlp_large",
        "tcn_gru_micro", "tcn_gru_small", "tcn_gru_base", "tcn_gru_large",
        "set_message_gru_micro", "set_message_gru_small", "set_message_gru_base", "set_message_gru_large",
    ]
    assert contract["claims"]["denylist"] == [
        "dataset_accessed", "training_executed", "transfer_improved", "opportunity",
        "marl", "role_or_selector_policy", "topology_search", "hardware_or_energy_result",
    ]


def test_contract_is_deterministic_and_never_resolves_data(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_n1_anchor_pretraining_config()

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("N1 design must not resolve or open datasets")

    import autorole.data.paths as data_paths

    monkeypatch.setattr(data_paths, "resolve_data_root", forbidden)
    assert build_n1_anchor_pretraining_contract(config) == build_n1_anchor_pretraining_contract(config)


def test_cli_is_read_only_and_does_not_expose_execute_flag(tmp_path: Path) -> None:
    script = Path("scripts/validate_n1_anchor_pretraining_contract.py")
    before = set(tmp_path.iterdir())
    completed = subprocess.run(
        [sys.executable, str(script)], cwd=Path.cwd(), check=False,
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert '"execute_authorized": false' in completed.stdout
    assert set(tmp_path.iterdir()) == before
    rejected = subprocess.run(
        [sys.executable, str(script), "--execute"], cwd=Path.cwd(), check=False,
        capture_output=True, text=True,
    )
    assert rejected.returncode == 2
    assert "unrecognized arguments: --execute" in rejected.stderr


@pytest.mark.parametrize(
    "mutation",
    [
        lambda c: c["execution"].update(execute_authorized=True),
        lambda c: c["anchors"][0]["static_graph"].update(graph_identity="other"),
        lambda c: c["anchors"][1]["dataset_specific"].update(normalization="all_splits"),
        lambda c: c["model_boundary"].update(shared_components=["sensor_encoder_core"]),
        lambda c: c["objectives"].update(causal_context="future_messages"),
        lambda c: c["comparison"].update(matched_total_update_budget=False),
        lambda c: c["split_and_provenance"].update(normalization_fit_scope="all_groups"),
        lambda c: c["evaluation"].update(resource_quality_join="different_checkpoints_allowed"),
        lambda c: c["implementation_blockers"].update(current_pretrain_cli="already_ready"),
        lambda c: c["kill_criteria"].update(no_tuning_or_extra_seed_after_kill=False),
        lambda c: c["claims"]["denylist"].pop(),
    ],
)
def test_semantic_attacks_fail_closed(mutation) -> None:
    contract = deepcopy(_contract())
    mutation(contract)
    with pytest.raises(ValueError, match="semantic, N0 roster, or static graph"):
        validate_n1_anchor_pretraining_contract(contract)


def test_unknown_missing_and_n0_candidate_attacks_fail_closed() -> None:
    unknown = deepcopy(_contract())
    unknown["unexpected"] = True
    with pytest.raises(ValueError, match="unexpected keys"):
        validate_n1_anchor_pretraining_contract(unknown)

    missing = deepcopy(_contract())
    missing.pop("evaluation")
    with pytest.raises(ValueError, match="unexpected keys"):
        validate_n1_anchor_pretraining_contract(missing)

    roster = deepcopy(_contract())
    roster["n0_candidates"][0]["exact_shared_parameter_count"] = 1
    with pytest.raises(ValueError, match="N0 roster"):
        validate_n1_anchor_pretraining_contract(roster)


def test_duplicate_json_key_and_raw_change_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = CONFIG_PATH.read_bytes()
    duplicate = raw.replace(b'"schema_version": 1', b'"schema_version": 0, "schema_version": 1', 1)
    monkeypatch.setattr(Path, "read_bytes", lambda *args, **kwargs: duplicate)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_n1_anchor_pretraining_config()

    monkeypatch.undo()
    changed = raw.replace(b'"execute_authorized": false', b'"execute_authorized": true', 1)
    monkeypatch.setattr(Path, "read_bytes", lambda *args, **kwargs: changed)
    with pytest.raises(ValueError, match="raw SHA-256"):
        load_n1_anchor_pretraining_config()


def test_independent_semantics_reject_resigned_objective_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    document = json.loads(CONFIG_PATH.read_bytes())
    document["objectives"]["causal_self_supervised"][2] = "future_context_recovery"
    raw, raw_digest, semantic = _resigned(document)
    monkeypatch.setattr(Path, "read_bytes", lambda *args, **kwargs: raw)
    monkeypatch.setattr(n1, "EXPECTED_CONFIG_RAW_SHA256", raw_digest)
    monkeypatch.setattr(n1, "EXPECTED_CONFIG_SEMANTIC_SHA256", semantic)
    with pytest.raises(ValueError, match="objectives"):
        load_n1_anchor_pretraining_config()


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda c: c["anchors"][0]["static_graph"].update(
                graph_semantics="registered_static_native_sensor_graph"
            ),
            "static graph",
        ),
        (
            lambda c: c["anchors"][1]["static_graph"].update(
                graph_semantics="registered_seeded_static_virtual_policy_graph_physical_geometry"
            ),
            "static graph",
        ),
        (
            lambda c: c["implementation_blockers"].update(
                received_context_objective="implemented"
            ),
            "implementation blockers",
        ),
        (
            lambda c: c["implementation_blockers"].update(
                indoor_fire_provenance="paper_eligible"
            ),
            "implementation blockers",
        ),
        (
            lambda c: c["implementation_blockers"]["required_child_capabilities"].pop(),
            "implementation blockers",
        ),
    ],
)
def test_resigned_graph_and_implementation_blocker_attacks_fail_closed(
    monkeypatch: pytest.MonkeyPatch, mutate, message: str,
) -> None:
    document = json.loads(CONFIG_PATH.read_bytes())
    mutate(document)
    raw, raw_digest, semantic = _resigned(document)
    monkeypatch.setattr(Path, "read_bytes", lambda *args, **kwargs: raw)
    monkeypatch.setattr(n1, "EXPECTED_CONFIG_RAW_SHA256", raw_digest)
    monkeypatch.setattr(n1, "EXPECTED_CONFIG_SEMANTIC_SHA256", semantic)
    with pytest.raises(ValueError, match=message):
        load_n1_anchor_pretraining_config()


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c.update(schema_version=True), "schema_version"),
        (lambda c: c["optimization_budget"].update(self_supervised_epochs=True), "epochs"),
        (lambda c: c["optimization_budget"].update(learning_rate=True), "learning rate"),
    ],
)
def test_config_integer_and_numeric_fields_reject_bool_after_resign(
    monkeypatch: pytest.MonkeyPatch, mutate, message: str,
) -> None:
    document = json.loads(CONFIG_PATH.read_bytes())
    mutate(document)
    raw, raw_digest, semantic = _resigned(document)
    monkeypatch.setattr(Path, "read_bytes", lambda *args, **kwargs: raw)
    monkeypatch.setattr(n1, "EXPECTED_CONFIG_RAW_SHA256", raw_digest)
    monkeypatch.setattr(n1, "EXPECTED_CONFIG_SEMANTIC_SHA256", semantic)
    with pytest.raises(ValueError, match=message):
        load_n1_anchor_pretraining_config()

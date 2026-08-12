from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.experiment.multistage_nas_marl_contract import (
    CONTRACT_PATH,
    EXPECTED_CONTRACT_SHA256,
    load_multistage_contract,
    validate_multistage_contract,
)
from autorole.experiment.multistage_nas_marl_schema import EXACT_MAPPING_KEYS


def _contract() -> dict:
    return load_multistage_contract(CONTRACT_PATH)["contract"]


def _mapping_at_schema_path(contract: dict, path: str) -> dict:
    value = contract
    for token in path.split(".")[1:]:
        if token.endswith("[]"):
            value = value[token[:-2]][0]
        else:
            value = value[token]
    return value


def test_canonical_contract_is_strictly_valid_and_non_executable() -> None:
    report = load_multistage_contract(CONTRACT_PATH)

    assert report["contract_sha256"] == EXPECTED_CONTRACT_SHA256
    assert report["execute_authorized"] is False
    assert report["stages"] == [
        "n0_structure_and_graph_suite_freeze",
        "n1_anchor_pretraining",
        "g2_parent_gate",
        "n2_opportunity_transfer",
        "n3_pareto_promotion",
        "n4_marl_screen",
        "g3_formal_comparison",
    ]
    assert report["candidate_count"] == 12
    assert report["maximum_marl_candidates"] == 3
    assert report["formal_seed_count"] == 5


def test_validation_cli_is_read_only_and_has_no_execute_flag(tmp_path: Path) -> None:
    script = Path("scripts/validate_multistage_nas_marl_contract.py")
    before = set(tmp_path.iterdir())

    completed = subprocess.run(
        [sys.executable, str(script), "--contract", str(CONTRACT_PATH)],
        cwd=Path.cwd(),
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert '"execute_authorized": false' in completed.stdout
    assert set(tmp_path.iterdir()) == before
    rejected = subprocess.run(
        [sys.executable, str(script), "--execute"],
        cwd=Path.cwd(),
        check=False,
        capture_output=True,
        text=True,
    )
    assert rejected.returncode == 2
    assert "unrecognized arguments: --execute" in rejected.stderr


def test_contract_copy_and_raw_byte_change_fail_closed(tmp_path: Path) -> None:
    copied = tmp_path / CONTRACT_PATH.name
    copied.write_bytes(CONTRACT_PATH.read_bytes())
    with pytest.raises(ValueError, match="canonical contract path"):
        load_multistage_contract(copied)

    changed = CONTRACT_PATH.read_text(encoding="utf-8").replace(
        "execute_authorized: false", "execute_authorized: true", 1
    )
    changed_path = tmp_path / "changed.yaml"
    changed_path.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_multistage_contract(
            changed_path,
            require_canonical_path=False,
            require_expected_sha=True,
        )


def test_duplicate_yaml_key_is_rejected_before_semantic_validation(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text("schema: one\nschema: two\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate YAML key"):
        load_multistage_contract(
            duplicate, require_canonical_path=False, require_expected_sha=False
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda c: c["execution"].update(execute_authorized=True),
            "execute_authorized",
        ),
        (
            lambda c: c["entry_gate"]["parent_gate"].update(
                on_failure="rerun_nas_to_rescue_opportunity_g2"
            ),
            "G2 failure",
        ),
        (
            lambda c: c["topology"].update(physical_topology_mutable=True),
            "physical topology",
        ),
        (
            lambda c: c["runtime_actions"]["dynamic_actions"].append(
                "topology_rewire"
            ),
            "dynamic actions",
        ),
        (
            lambda c: c["routing"].update(hop_count_penalty=0.1),
            "hop-count penalty",
        ),
        (
            lambda c: c["routing"].update(allowed_hops=[0, 1, 2]),
            "hop set",
        ),
        (
            lambda c: c["nas"]["families"].append(
                {"id": "transformer", "block": "attention"}
            ),
            "three model families",
        ),
        (
            lambda c: c["nas"].update(parameter_tiers=c["nas"]["parameter_tiers"][:2]),
            "parameter tiers",
        ),
        (
            lambda c: c["transfer_comparison"].update(
                regimes=["scratch", "pretrained_finetune"]
            ),
            "transfer regimes",
        ),
        (
            lambda c: c["g3_matrix"].update(formal_seeds=[7, 13, 23]),
            "five formal seeds",
        ),
        (
            lambda c: c["promotion"].update(maximum_marl_candidates=4),
            "at most three",
        ),
        (
            lambda c: c["resource_evidence"]["provisional_energy"].update(
                pareto_eligible=True
            ),
            "provisional energy",
        ),
        (
            lambda c: c["resource_evidence"]["measured_energy"].update(
                available_at_design=True
            ),
            "measured energy",
        ),
        (
            lambda c: c["datasets"][0]["allowed_train_design"].append("S3"),
            "dataset split",
        ),
        (
            lambda c: c["baselines"]["selector"].__setitem__(
                2, "additive_v1_recomputed"
            ),
            "historical negative",
        ),
        (
            lambda c: c["metrics"]["primary_g3_alternatives"].update(
                task_relative_improvement_min=0.0
            ),
            "G3 thresholds",
        ),
        (
            lambda c: c["kill_criteria"]["before_opportunity_transfer"].remove(
                "g2_not_passed"
            ),
            "kill criteria",
        ),
    ],
)
def test_semantic_attacks_fail_closed(mutation, message: str) -> None:
    contract = deepcopy(_contract())
    mutation(contract)

    with pytest.raises(ValueError, match=message):
        validate_multistage_contract(contract)


def test_unknown_fields_and_dataset_normalization_leak_fail_closed() -> None:
    unknown = deepcopy(_contract())
    unknown["execution"]["approval"] = "self"
    with pytest.raises(ValueError, match="unexpected keys"):
        validate_multistage_contract(unknown)

    leaked = deepcopy(_contract())
    leaked["datasets"][0]["normalization"]["fit_scope"] = "all_splits"
    with pytest.raises(ValueError, match="normalization"):
        validate_multistage_contract(leaked)


@pytest.mark.parametrize("schema_path", sorted(EXACT_MAPPING_KEYS))
def test_every_registered_mapping_rejects_unknown_and_missing_keys(
    schema_path: str,
) -> None:
    unknown = deepcopy(_contract())
    _mapping_at_schema_path(unknown, schema_path)["__unknown_contract_field__"] = True
    with pytest.raises(ValueError, match="unexpected keys"):
        validate_multistage_contract(unknown)

    missing = deepcopy(_contract())
    target = _mapping_at_schema_path(missing, schema_path)
    target.pop(sorted(target)[0])
    with pytest.raises(ValueError, match="unexpected keys"):
        validate_multistage_contract(missing)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda c: c["routing"].update(debug_free_context=True), "routing"),
        (lambda c: c["routing"].pop("path_rule"), "routing"),
        (
            lambda c: c["routing"].update(
                over_hop_cap_action="drop_without_charging_attempts"
            ),
            "over-hop-cap",
        ),
        (
            lambda c: c["cost_model"].update(
                tx_byte_hop_includes_headers_and_all_attempts=False
            ),
            "TX byte-hop",
        ),
        (
            lambda c: c["pretraining"].update(
                dataset_specific_components=["raw_adapter"]
            ),
            "dataset-specific",
        ),
        (
            lambda c: c["topology"].update(
                physical_opportunity_radio_claim=True
            ),
            "OPPORTUNITY physical-radio",
        ),
        (
            lambda c: c["cost_model"]["lagrangian"].update(free_cost=True),
            "lagrangian",
        ),
        (
            lambda c: c["cost_model"]["retry_cost_not_double_counted"].pop(
                "tx_energy_uses_attempt_bytes"
            ),
            "retry_cost_not_double_counted",
        ),
    ],
)
def test_nested_schema_and_cost_attacks_fail_closed(mutation, message: str) -> None:
    contract = deepcopy(_contract())
    mutation(contract)

    with pytest.raises(ValueError, match=message):
        validate_multistage_contract(contract)


def test_pre_g2_and_post_g2_authority_are_separated() -> None:
    contract = _contract()
    entry = contract["entry_gate"]

    assert entry["pre_g2"]["allowed_stages"] == [
        "n0_structure_and_graph_suite_freeze",
        "n1_anchor_pretraining",
    ]
    assert entry["pre_g2"]["allowed_datasets"] == [
        "uci_hydraulic_ps1",
        "indoor_fire",
        "intel_lab",
    ]
    assert entry["pre_g2"]["opportunity_access"] == "forbidden"
    assert entry["pre_g2"]["marl_or_result_claim"] == "forbidden"
    assert entry["parent_gate"]["required_terminal_decision"] == "pass"
    assert entry["post_g2"]["allowed_stages"] == [
        "n2_opportunity_transfer",
        "n3_pareto_promotion",
        "n4_marl_screen",
        "g3_formal_comparison",
    ]


def test_each_experiment_requires_a_preregistered_static_graph_hash() -> None:
    contract = _contract()
    topology = contract["topology"]

    assert topology["mode"] == "per_experiment_preregistered_static_graph_suite"
    assert topology["topology_is_search_axis"] is False
    assert topology["physical_opportunity_radio_claim"] is False
    assert [entry["experiment_scope"] for entry in topology["graph_suite"]] == [
        "uci_anchor_pretraining",
        "indoor_anchor_pretraining",
        "intel_anchor_pretraining",
        "opportunity_post_g2_transfer_and_marl",
    ]
    assert all(entry["graph_sha256"] is None for entry in topology["graph_suite"])
    assert all(
        entry["hash_state"] == "required_in_approved_child_before_experiment"
        for entry in topology["graph_suite"]
    )
    assert topology["graph_suite"][-1]["graph_semantics"] == (
        "registered_static_policy_graph_not_physical_radio_measurement"
    )

    unknown = deepcopy(contract)
    unknown["topology"]["graph_suite"][0]["unregistered"] = True
    with pytest.raises(ValueError, match="graph_suite"):
        validate_multistage_contract(unknown)

    missing = deepcopy(contract)
    missing["topology"]["graph_suite"][0].pop("hash_state")
    with pytest.raises(ValueError, match="graph_suite"):
        validate_multistage_contract(missing)


def test_g3_cost_and_resource_boundaries_are_explicit() -> None:
    contract = _contract()

    assert contract["cost_model"]["charged_components"] == [
        "sense",
        "tx_byte_hop",
        "rx_byte_hop",
        "listen_time_us",
        "retry_attempt",
        "decision_latency_us",
        "compute_tier_cycles",
        "role_switch_l1",
    ]
    assert contract["routing"]["hop_count_penalty"] is None
    assert contract["resource_evidence"]["stack"]["aggregation"] == "separate"
    assert contract["resource_evidence"]["runtime"]["compute_and_end_to_end_separate"] is True
    assert contract["resource_evidence"]["measured_energy"]["value"] is None

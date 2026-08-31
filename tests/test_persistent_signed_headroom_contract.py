from __future__ import annotations

import json
from pathlib import Path

import pytest

from autorole.experiment.persistent_signed_headroom_contract import (
    POWER_AFFORDABILITY_RULE,
    SEED_FIELDS,
    load_signed_headroom_contract,
)
from autorole.experiment.persistent_signed_headroom_episode import dry_run_readiness


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT / "configs/experiments/persistent_signed_paid_h3_headroom_train_v1.json"
)


def _document() -> dict[str, object]:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def _write(tmp_path: Path, document: dict[str, object]) -> Path:
    target = tmp_path / "config.json"
    target.write_text(json.dumps(document), encoding="utf-8")
    return target


def test_frozen_rosters_seed_split_and_privileged_ineligibility() -> None:
    contract = load_signed_headroom_contract(CONFIG)
    assert len(contract.fit_cases) == 2
    assert len(contract.admission_cases) == 6
    for field in SEED_FIELDS:
        assert not (
            {getattr(case, field) for case in contract.fit_cases}
            & {getattr(case, field) for case in contract.admission_cases}
        )
    all_seeds = [
        getattr(case, field)
        for case in contract.fit_cases + contract.admission_cases
        for field in SEED_FIELDS
    ]
    assert len(all_seeds) == len(set(all_seeds))
    assert contract.document["execution"]["fresh_cases"] == []
    union = contract.arm("causal_global_union")
    future = contract.arm("future_aware_global")
    grid = contract.arm("fit_grid_static_reporters")
    assert grid.gate_role == "control"
    assert len(contract.protocol.static_candidate_reporters) == 5
    with pytest.raises(KeyError):
        contract.arm("train_best_static")
    with pytest.raises(KeyError):
        contract.arm("paid_h3_no_persistence")
    assert contract.document["gate"]["ablation_sources"] == {
        "paid_h3_no_messages": "candidate_exact_trace_payload_hidden",
        "paid_h3_no_persistence": (
            "matched_direct_same_information_direct_control_reused_no_separate_rollout"
        ),
    }
    assert not union.admission_eligible and not union.telemetry_accounted
    assert not future.admission_eligible and not future.telemetry_accounted
    assert future.information_scope == "noncausal_future_truth"
    assert contract.execution.review_status == "go"
    assert contract.execution.scientific_run_authorized is True
    assert contract.execution.actual_authorized
    assert contract.document["observation_contract"][
        "power_affordability"
    ] == POWER_AFFORDABILITY_RULE
    assert contract.document["resource_cost"] == {
        name: getattr(contract.resource_cost, name)
        for name in contract.resource_cost.__dataclass_fields__
    }
    contract.require_actual_authority()


@pytest.mark.parametrize(
    ("section", "key", "replacement"),
    [
        ("physical", "event_sigma_m", 19.0),
        ("transport", "max_retries", 1),
        ("resource_cost", "battery_per_sensing_op", 3),
        ("protocol", "persistent_enter_delta_q7", 13),
        ("observation_contract", "consumer", "node_1"),
        ("observation_contract", "power_affordability", "axis_masks_only"),
        (
            "prediction_availability_contract",
            "application_age",
            "caller_selected_age",
        ),
        ("gate", "minimum_relative_mse_gain", 0.16),
        ("execution", "retained_output_path", "outputs/changed.json"),
    ],
)
def test_every_scientific_section_is_sha_frozen(
    tmp_path: Path, section: str, key: str, replacement: object
) -> None:
    document = _document()
    document[section][key] = replacement
    with pytest.raises(ValueError):
        load_signed_headroom_contract(_write(tmp_path, document))


def test_base_seed_and_arm_mutations_fail_closed(tmp_path: Path) -> None:
    variants = []
    base = _document()
    changed_commit = json.loads(json.dumps(base))
    changed_commit["design_base_commit"] = "0" * 40
    variants.append(changed_commit)
    changed_seed = json.loads(json.dumps(base))
    changed_seed["admission_cases"][0]["event_seed"] += 1
    variants.append(changed_seed)
    changed_arm = json.loads(json.dumps(base))
    changed_arm["arms"][0]["telemetry_accounted"] = False
    variants.append(changed_arm)
    for index, document in enumerate(variants):
        target = tmp_path / f"variant-{index}.json"
        target.write_text(json.dumps(document), encoding="utf-8")
        with pytest.raises(ValueError):
            load_signed_headroom_contract(target)


def test_canonical_go_and_pending_copy_preserve_atomic_transition(
    tmp_path: Path,
) -> None:
    canonical = load_signed_headroom_contract(CONFIG)
    assert canonical.execution.actual_authorized
    canonical.require_actual_authority()

    document = _document()
    document["execution"]["review_status"] = "pending_independent_review"
    document["execution"]["scientific_run_authorized"] = False
    pending = load_signed_headroom_contract(_write(tmp_path, document))
    assert not pending.execution.actual_authorized
    with pytest.raises(RuntimeError, match="review_status=go"):
        pending.require_actual_authority()

    for status, authority in (
        ("go", False),
        ("pending_independent_review", True),
    ):
        mismatched = _document()
        mismatched["execution"]["review_status"] = status
        mismatched["execution"]["scientific_run_authorized"] = authority
        with pytest.raises(ValueError, match="change atomically"):
            load_signed_headroom_contract(_write(tmp_path, mismatched))


def test_dry_readiness_is_hash_stable_and_never_scientific() -> None:
    contract = load_signed_headroom_contract(CONFIG)
    first = dry_run_readiness(contract)
    second = dry_run_readiness(contract)
    assert first == second
    assert first["scientific_run"] is False
    assert first["contract"]["execution"]["review_status"] == "go"
    assert first["contract"]["execution"]["scientific_run_authorized"] is True
    assert first["fresh_evaluation_present"] is False
    assert len(first["cases"]) == 8
    assert all(row["maximum_path_hops"] <= 3 for row in first["cases"])
    json.dumps(first, sort_keys=True, allow_nan=False)

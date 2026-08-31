from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import autorole.experiment.persistent_signed_kernel_filter_runtime as runtime_module
from autorole.experiment.persistent_signed_kernel_filter_contract import (
    FROZEN_DESIGN_SHA256,
    load_kernel_filter_contract,
)
from autorole.experiment.persistent_signed_kernel_filter_execution import (
    execute_kernel_engineering_smoke,
)
from autorole.experiment.persistent_signed_kernel_filter_runtime import (
    build_kernel_episode,
    dry_run_kernel_readiness,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/persistent_signed_causal_kernel_filter_train_v1.json"


def _document() -> dict[str, object]:
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _load_document(document: dict[str, object]):
    return load_kernel_filter_contract(
        CONFIG,
        snapshot_bytes=json.dumps(document, sort_keys=True).encode("utf-8"),
    )


def test_canonical_contract_is_tune_authorized_and_design_frozen() -> None:
    contract = load_kernel_filter_contract(CONFIG)
    assert contract.config_sha256 != FROZEN_DESIGN_SHA256
    assert contract.execution.tune_actual_authorized
    assert not contract.execution.admission_actual_authorized
    assert [row.name for row in contract.candidates] == [
        "gaussian_sigma8m_q12",
        "gaussian_sigma12m_q12",
        "gaussian_sigma18m_q12",
    ]
    assert [row.case_id for row in contract.fit_cases] == ["fit_0", "fit_1"]
    assert [row.case_id for row in contract.tune_cases] == ["tune_0", "tune_1"]
    assert [row.case_id for row in contract.admission_cases] == [
        f"train_{index}" for index in range(6)
    ]
    seeds = tuple(
        seed
        for row in contract.fit_cases + contract.tune_cases + contract.admission_cases
        for seed in row.seed_values()
    )
    probe = contract.document["development_probe"]
    assert isinstance(probe, dict)
    probe_seeds = {
        seed for row in probe["layout_event_background_seeds"] for seed in row
    }
    assert len(seeds) == len(set(seeds)) == 80
    assert set(seeds).isdisjoint(probe_seeds)


@pytest.mark.parametrize(
    ("section", "field", "replacement"),
    [
        ("protocol", "steps", 63),
        ("kernel_candidates", 1, {"name": "bad", "sigma_m": 12.0, "weight_fraction_bits": 12}),
        ("physical", "radio_max_range_m", 41.0),
        ("transport", "max_retries", 1),
        ("resource_cost", "rich_compute_units", 3),
        ("selection_and_gate", "aggregate_relative_mse_gain_required", 0.14),
        ("development_probe", "sample_hold_macro_mse", 0.0),
    ],
)
def test_any_design_mutation_fails_closed(
    section: str, field: object, replacement: object
) -> None:
    document = _document()
    target = document[section]
    assert isinstance(target, (dict, list))
    target[field] = replacement  # type: ignore[index]
    with pytest.raises(ValueError):
        _load_document(document)


def test_authority_must_change_as_a_pair() -> None:
    document = _document()
    execution = document["execution"]
    assert isinstance(execution, dict)
    execution["tune_authorized"] = False
    with pytest.raises(ValueError, match="authority must change"):
        _load_document(document)
    document = _document()
    execution = document["execution"]
    assert isinstance(execution, dict)
    execution.update({"tune_review_status": "pending", "tune_authorized": False})
    loaded = _load_document(document)
    assert not loaded.execution.tune_actual_authorized
    assert loaded.config_sha256 == FROZEN_DESIGN_SHA256


def test_dry_readiness_checks_all_ten_public_topologies_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = load_kernel_filter_contract(CONFIG)

    def forbidden(*_args, **_kwargs):
        pytest.fail("dry readiness materialized a hidden task/fault/resource tape")

    monkeypatch.setattr(runtime_module, "generate_signed_multi_event_tape", forbidden)
    monkeypatch.setattr(runtime_module, "generate_persistent_fault_tape", forbidden)
    monkeypatch.setattr(runtime_module, "generate_persistent_resource_tape", forbidden)
    result = dry_run_kernel_readiness(contract)
    assert len(result["cases"]) == 10
    assert max(row["maximum_tree_depth"] for row in result["cases"]) <= 3
    assert all(
        row["task_fault_link_resource_transport_materialized"] is False
        for row in result["cases"]
    )
    assert result["scientific_run"] is False
    assert result["writes_output"] is False


def test_pending_admission_rejects_before_task_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = load_kernel_filter_contract(CONFIG)

    def forbidden(*_args, **_kwargs):
        pytest.fail("pending admission reached task materialization")

    monkeypatch.setattr(runtime_module, "generate_signed_multi_event_tape", forbidden)
    with pytest.raises(RuntimeError, match="admission task materialization"):
        build_kernel_episode(
            contract,
            contract.admission_cases[0],
            arm_name="legal_local_delta_age_same_cut",
        )


def test_pending_engineering_trace_completes_without_truth_release() -> None:
    contract = load_kernel_filter_contract(CONFIG)
    smoke = execute_kernel_engineering_smoke(
        contract,
        contract.fit_cases[0],
        mode="legal_local_delta_age_same_cut",
        node_order=tuple(reversed(range(20))),
    )
    assert smoke.completed_steps == 64
    assert smoke.scientific_evidence is False
    assert smoke.admission_eligible is False


def test_frozen_digest_is_the_normalized_document_digest() -> None:
    document = _document()
    execution = document["execution"]
    assert isinstance(execution, dict)
    execution.update({
        "tune_review_status": "pending",
        "tune_authorized": False,
        "admission_review_status": "pending",
        "admission_authorized": False,
    })
    canonical = json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    assert hashlib.sha256(canonical.encode()).hexdigest() == FROZEN_DESIGN_SHA256

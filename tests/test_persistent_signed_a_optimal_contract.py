from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import autorole.experiment.persistent_signed_a_optimal_screen as screen_module
import autorole.experiment.persistent_signed_kernel_filter_runtime as runtime_module
from autorole.experiment.persistent_signed_a_optimal_contract import (
    COMPLETE_CONTROL_ORDER,
    EXPECTED_CASE_BASES,
    FROZEN_DESIGN_SHA256,
    load_a_optimal_contract,
)
from autorole.experiment.persistent_signed_a_optimal_screen import (
    dry_run_a_optimal_readiness,
    run_a_optimal_screen,
    verify_periodic_lineage,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT
    / "configs/experiments/persistent_signed_public_a_optimal_kernel_train_v1.json"
)


def _document() -> dict[str, object]:
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _load(document: dict[str, object]):
    return load_a_optimal_contract(
        CONFIG, snapshot_bytes=json.dumps(document, sort_keys=True).encode("utf-8")
    )


def test_canonical_contract_is_authorized_new_seeded_and_source_bound() -> None:
    contract = load_a_optimal_contract(CONFIG)
    assert contract.execution.tune_actual_authorized
    assert not contract.execution.admission_actual_authorized
    assert contract.config_sha256 != FROZEN_DESIGN_SHA256
    assert contract.candidates[0].name == "gaussian_sigma12m_q12"
    assert contract.manifest()["complete_control_order"] == list(COMPLETE_CONTROL_ORDER)
    assert not contract.admission_cases
    assert tuple(
        row.layout_seed for row in contract.fit_cases + contract.screen_cases
    ) == EXPECTED_CASE_BASES
    seeds = tuple(
        seed
        for row in contract.fit_cases + contract.screen_cases
        for seed in row.seed_values()
    )
    assert len(seeds) == len(set(seeds)) == 64
    verify_periodic_lineage(contract)


@pytest.mark.parametrize(
    ("section", "field", "replacement"),
    [
        ("protocol", "steps", 63),
        ("fixed_kernel", "sigma_m", 11.0),
        ("public_a_optimal_schedule", "measurement_noise_q12", 255),
        ("public_a_optimal_schedule", "process_noise_q12_per_step", 127),
        ("lineage", "source_result_sha256", "0" * 64),
        ("physical", "radio_max_range_m", 41.0),
        ("transport", "max_retries", 1),
        ("resource_cost", "rich_compute_units", 3),
        ("selection_and_gate", "minimum_relative_mse_gain_vs_same_trace", 0.14),
    ],
)
def test_every_scientific_design_mutation_fails_closed(
    section: str, field: str, replacement: object
) -> None:
    document = _document()
    target = document[section]
    assert isinstance(target, dict)
    target[field] = replacement
    with pytest.raises(ValueError):
        _load(document)


def test_authority_is_only_one_paired_normalized_transition() -> None:
    document = _document()
    execution = document["execution"]
    assert isinstance(execution, dict)
    execution["screen_review_status"] = "pending"
    with pytest.raises(ValueError, match="paired state"):
        _load(document)
    execution["screen_authorized"] = False
    contract = _load(document)
    assert not contract.execution.tune_actual_authorized
    assert contract.config_sha256 == FROZEN_DESIGN_SHA256
    normalized = json.loads(contract.canonical_json)
    normalized["execution"].update(
        {"screen_review_status": "pending", "screen_authorized": False}
    )
    canonical = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    assert hashlib.sha256(canonical.encode()).hexdigest() == FROZEN_DESIGN_SHA256


def test_dry_readiness_builds_only_public_geometry_kernel_and_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = load_a_optimal_contract(CONFIG)

    def forbidden(*_args, **_kwargs):
        pytest.fail("A-optimal dry run materialized a hidden tape")

    monkeypatch.setattr(runtime_module, "generate_signed_multi_event_tape", forbidden)
    monkeypatch.setattr(runtime_module, "generate_persistent_fault_tape", forbidden)
    monkeypatch.setattr(runtime_module, "generate_persistent_resource_tape", forbidden)
    result = dry_run_a_optimal_readiness(contract)
    assert len(result["cases"]) == 8
    assert max(row["maximum_tree_depth"] for row in result["cases"]) <= 3
    assert len({row["schedule_sha256"] for row in result["cases"]}) == 8
    assert all(
        not row["task_fault_link_resource_transport_materialized"]
        for row in result["cases"]
    )


def test_pending_screen_rejects_before_lineage_or_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _document()
    execution = document["execution"]
    assert isinstance(execution, dict)
    execution.update({"screen_review_status": "pending", "screen_authorized": False})
    contract = _load(document)

    def forbidden(*_args, **_kwargs):
        pytest.fail("pending A-optimal screen reached lineage or task materialization")

    monkeypatch.setattr(screen_module, "verify_periodic_lineage", forbidden)
    monkeypatch.setattr(screen_module, "_fit_static", forbidden)
    with pytest.raises(RuntimeError, match="requires go/true"):
        run_a_optimal_screen(contract)

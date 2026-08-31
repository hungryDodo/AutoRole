from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import autorole.experiment.persistent_signed_kernel_filter_runtime as runtime_module
import autorole.experiment.persistent_signed_periodic_kernel_screen as screen_module
from autorole.experiment.persistent_signed_kernel_filter_contract import (
    load_kernel_filter_contract,
)
from autorole.experiment.persistent_signed_kernel_filter_runtime import (
    dry_run_kernel_readiness,
)
from autorole.experiment.persistent_signed_periodic_kernel_contract import (
    EXPECTED_CASE_BASES,
    FIXED_TRACE_ARM,
    FROZEN_DESIGN_SHA256,
    load_periodic_kernel_contract,
)
from autorole.experiment.persistent_signed_periodic_kernel_screen import (
    run_periodic_kernel_screen,
    verify_kernel_lineage,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/persistent_signed_periodic_kernel_pareto_train_v1.json"
OLD_CONFIG = ROOT / "configs/experiments/persistent_signed_causal_kernel_filter_train_v1.json"


def _document() -> dict[str, object]:
    value = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _load(document: dict[str, object]):
    return load_periodic_kernel_contract(
        CONFIG, snapshot_bytes=json.dumps(document, sort_keys=True).encode("utf-8")
    )


def test_canonical_contract_is_go_fixed_and_source_bound() -> None:
    contract = load_periodic_kernel_contract(CONFIG)
    assert contract.execution.tune_actual_authorized
    assert not contract.execution.admission_actual_authorized
    assert contract.config_sha256 != FROZEN_DESIGN_SHA256
    assert contract.candidates[0].name == "gaussian_sigma12m_q12"
    assert contract.manifest()["fixed_trace_arm"] == FIXED_TRACE_ARM
    assert [row.case_id for row in contract.fit_cases] == ["fit_0", "fit_1"]
    assert [row.case_id for row in contract.screen_cases] == [
        f"screen_{index}" for index in range(6)
    ]
    assert not contract.admission_cases
    seeds = tuple(
        seed
        for row in contract.fit_cases + contract.screen_cases
        for seed in row.seed_values()
    )
    assert len(seeds) == len(set(seeds)) == 64
    assert tuple(row.layout_seed for row in contract.fit_cases + contract.screen_cases) == EXPECTED_CASE_BASES
    verify_kernel_lineage(contract)


@pytest.mark.parametrize(
    ("section", "field", "replacement"),
    [
        ("protocol", "steps", 63),
        ("fixed_kernel", "sigma_m", 11.0),
        ("lineage", "source_result_sha256", "0" * 64),
        ("physical", "radio_max_range_m", 41.0),
        ("transport", "max_retries", 1),
        ("resource_cost", "rich_compute_units", 3),
        ("selection_and_gate", "minimum_relative_mse_gain_vs_same_trace", 0.14),
    ],
)
def test_any_scientific_design_mutation_fails_closed(
    section: str, field: str, replacement: object
) -> None:
    document = _document()
    target = document[section]
    assert isinstance(target, dict)
    target[field] = replacement
    with pytest.raises(ValueError):
        _load(document)


def test_authority_is_one_paired_transition() -> None:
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


def test_frozen_digest_normalizes_only_screen_authority() -> None:
    document = _document()
    execution = document["execution"]
    assert isinstance(execution, dict)
    execution.update({
        "screen_review_status": "pending",
        "screen_authorized": False,
    })
    canonical = json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    assert hashlib.sha256(canonical.encode()).hexdigest() == FROZEN_DESIGN_SHA256


def test_dry_readiness_is_public_topology_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = load_periodic_kernel_contract(CONFIG)

    def forbidden(*_args, **_kwargs):
        pytest.fail("periodic-kernel dry run materialized a hidden tape")

    monkeypatch.setattr(runtime_module, "generate_signed_multi_event_tape", forbidden)
    monkeypatch.setattr(runtime_module, "generate_persistent_fault_tape", forbidden)
    monkeypatch.setattr(runtime_module, "generate_persistent_resource_tape", forbidden)
    result = dry_run_kernel_readiness(contract)
    assert len(result["cases"]) == 8
    assert max(row["maximum_tree_depth"] for row in result["cases"]) <= 3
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
    execution.update({
        "screen_review_status": "pending",
        "screen_authorized": False,
    })
    contract = _load(document)

    def forbidden(*_args, **_kwargs):
        pytest.fail("pending screen reached lineage or task materialization")

    monkeypatch.setattr(screen_module, "verify_kernel_lineage", forbidden)
    monkeypatch.setattr(screen_module, "_fit_static", forbidden)
    with pytest.raises(RuntimeError, match="requires go/true"):
        run_periodic_kernel_screen(contract)


def test_closed_kernel_contract_manifest_remains_compatible() -> None:
    contract = load_kernel_filter_contract(OLD_CONFIG)
    manifest = contract.manifest()
    assert manifest["experiment_id"] == "persistent_signed_causal_kernel_filter_train_v1"
    assert manifest["design_base_commit"] == "3f6422d5c0d09b5445bde488c192eabc296431a0"

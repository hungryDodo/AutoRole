from __future__ import annotations

from copy import deepcopy

import pytest

import autorole.train.opportunity_pair_interaction_validation_nested as nested_validation
from autorole.train.opportunity_information_prepare import RUN_NAMES
from test_opportunity_pair_interaction_lifecycle import (
    FAIL_ACTION,
    PASS_ACTION,
    _fit_diagnostics,
    _unbound,
    lifecycle,
)


def test_strict_unbound_validation_rejects_row_budget_and_action_forgery() -> None:
    actions = {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION}
    with pytest.raises(ValueError, match="row count disagrees"):
        lifecycle.validate_unbound(_unbound(row_count=5_399), actions)
    attacked = _unbound()
    attacked["budget"]["reporter_embedding_shared_weight_parameters"] = 123
    with pytest.raises(ValueError, match="budget"):
        lifecycle.validate_unbound(attacked, actions)


def test_fit_rows_and_optimizer_updates_are_derived_from_schedule_lengths() -> None:
    compact = _unbound(windows_per_group=3)
    actions = {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION}
    lifecycle.validate_unbound(compact, actions)
    diagnostics = compact["training_provenance_by_fold"]["ADL1"][
        "fit_diagnostics_by_kind"
    ]["local"]
    assert diagnostics["row_count"] == 900
    assert diagnostics["optimizer_updates"] == 8

    attacked = deepcopy(compact)
    attacked["training_provenance_by_fold"]["ADL1"][
        "fit_diagnostics_by_kind"
    ]["local"]["optimizer_updates"] = 16
    with pytest.raises(ValueError, match="fit diagnostics values"):
        lifecycle.validate_unbound(attacked, actions)


def test_formal_manifest_fold_geometry_is_not_replaced_by_fixture_constants() -> None:
    windows = {
        "S1-ADL1": 798,
        "S1-ADL2": 503,
        "S1-ADL3": 519,
        "S1-ADL4": 514,
        "S1-ADL5": 470,
        "S1-Drill": 858,
        "S2-ADL1": 668,
        "S2-ADL2": 471,
        "S2-ADL3": 534,
        "S2-ADL4": 511,
        "S2-ADL5": 496,
        "S2-Drill": 833,
    }
    expected = {
        held: 30 * sum(
            count for group, count in windows.items()
            if not group.endswith(f"-{held}")
        )
        for held in RUN_NAMES
    }
    assert expected == {
        "ADL1": 171_270,
        "ADL2": 186_030,
        "ADL3": 183_660,
        "ADL4": 184_500,
        "ADL5": 186_270,
        "Drill": 164_520,
    }
    expected_updates = {
        "ADL1": 336,
        "ADL2": 368,
        "ADL3": 360,
        "ADL4": 368,
        "ADL5": 368,
        "Drill": 328,
    }
    for held, row_count in expected.items():
        diagnostics = _fit_diagnostics(row_count)
        assert diagnostics["optimizer_updates"] == expected_updates[held]
        nested_validation._validate_diagnostics(diagnostics, row_count)
        for row_delta in (-1, 1):
            attacked = deepcopy(diagnostics)
            attacked["row_count"] += row_delta
            with pytest.raises(ValueError, match="row count disagrees"):
                nested_validation._validate_diagnostics(attacked, row_count)
        for update_delta in (-1, 1):
            attacked = deepcopy(diagnostics)
            attacked["optimizer_updates"] += update_delta
            with pytest.raises(ValueError, match="fit diagnostics values"):
                nested_validation._validate_diagnostics(attacked, row_count)
    attacked = _unbound()
    attacked["unbound_scope_action"] = PASS_ACTION
    with pytest.raises(ValueError, match="inconsistent"):
        lifecycle.validate_unbound(
            attacked, {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION}
        )

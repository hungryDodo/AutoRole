"""Assemble the full comparison matrix using only short synthetic fields."""
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import json

import pytest

from autorole.data import epa_aqs_pm25_tplus2_task_loss_factorial as evaluator
from autorole.data import epa_aqs_pm25_tplus2_task_loss_factorial_model as model
from test_epa_aqs_pm25_tplus2_task_loss_factorial_contract import fixture


def prepared_fixture():
    trace, label, _ = fixture()
    stamps = tuple(datetime(2023, month, 1, hour, tzinfo=timezone.utc)
                   for month in range(1, 13) for hour in range(8))
    trace = replace(trace, timestamps_gmt=stamps)
    plan = model._fit_plan_core(trace, label, (0, 1), 0)
    config = evaluator.load_factorial_config()
    prepared = {spec["id"]: (trace, label, plan) for spec in config["source"]["fields"]}
    return prepared, config


def test_frozen_evaluator_matrix_without_sources():
    prepared, config = prepared_fixture()
    result = evaluator.evaluate_prepared_fields(prepared, config, require_annual=False)
    assert len(result["rows"]) == 160
    assert len(result["mechanism_checks"]) == 24
    assert Counter(item["kind"] for item in result["comparisons"]) == {
        "candidate": 192, "diagnostic": 56, "decoder_only": 8,
    }
    assert result["checks"]["annual_inputs"] is False
    assert result["checks"]["held_values_opened"] is False
    assert result["decision"] == "SOURCE_FREE_SHAPE_CHECK_ONLY"
    # Synthetic shape checks never meet the annual budget/admission gate.
    assert not any(gate["pass"] for gate in result["candidate_gates"].values())
    identities = {}
    for row in result["rows"]:
        key = row["field"], row["phase"], row["selector"]
        if key in identities:
            assert identities[key] == row["action_sha256"]
        identities[key] = row["action_sha256"]
        if row["selector"] != model.CEILING:
            assert row["work"]["attempted_senses"] == 384
            assert row["work"]["decision_target_regret_mean"] >= -1e-12
        if row["decoder"] == model.DECODERS[1]:
            assert row["work"]["decision_target_brier_regret_mean"] >= -1e-12
        if row["selector"] in (model.DIAGNOSTIC, model.FUTURE_LOSS, model.FUTURE_UTILITY, model.CEILING):
            assert row["admission_eligible"] is False
    json.dumps(result, allow_nan=False)


def test_evaluator_rejects_incomplete_fields_and_short_actual_inputs():
    prepared, config = prepared_fixture()
    with pytest.raises(ValueError, match="annual"):
        evaluator.evaluate_prepared_fields(prepared, config)
    prepared.pop(next(iter(prepared)))
    with pytest.raises(ValueError, match="roster"):
        evaluator.evaluate_prepared_fields(prepared, config, require_annual=False)


def test_frozen_config_mutation_rejected_before_loading(tmp_path):
    path = tmp_path / "changed.yaml"
    path.write_text(evaluator.DEFAULT_CONFIG.read_text().replace("expected_rows: 160", "expected_rows: 80"))
    with pytest.raises(ValueError, match="frozen"):
        evaluator.load_factorial_config(path)
    config = evaluator.load_factorial_config()
    config["source"]["held_values_opened"] = True
    with pytest.raises(ValueError, match="frozen"):
        evaluator.load_parents(config)


def test_comparison_keys_are_unique_and_decoder_matched():
    cells = evaluator.policy_matrix()
    comparisons = evaluator.comparison_matrix()
    assert len(set(cells)) == len(cells) == 20
    assert len(set(comparisons)) == len(comparisons) == 32
    for left, right, kind in comparisons:
        if kind != "decoder_only":
            assert left.split("__")[-1] == right.split("__")[-1]

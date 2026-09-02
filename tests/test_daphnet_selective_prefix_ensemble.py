from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.train.daphnet_selective_prefix_ensemble import (
    AbstentionRecipe,
    CrossFitRecord,
    apply_abstention_recipe,
    recipe_grid,
    select_cross_fitted_recipe,
    validate_selective_ensemble_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_selective_prefix_ensemble.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_selective_prefix_ensemble.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_freezes_cross_fitted_abstention_and_legal_reference() -> None:
    config = validate_selective_ensemble_config(_config())
    assert len(recipe_grid(config)) == 30
    assert config["reference"]["primary"] == "nested_outer_train_selected_complete_control"
    assert config["scientific_boundary"]["outer_cross_fitted_recipe_selection"]
    assert not config["scientific_boundary"]["network_admission_eligible"]


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("data", "opened_subjects", [1], "roster"),
        ("data", "block_epochs", 2, "timing"),
        ("direct_model", "train_epochs", 10, "model budget"),
        ("abstention_grid", "minimum_agreeing_seeds", [1], "grid"),
        ("reference", "primary", "held_subject_best_complete_control_envelope", "reference"),
        ("gate", "minimum_subject_wins", 4, "gate"),
    ],
)
def test_config_rejects_post_design_mutation(section, field, value, match) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_selective_ensemble_config(config)


def test_abstention_requires_margin_votes_and_event_probability() -> None:
    risks = np.asarray([[0.0, 0.4, 0.5], [0.4, 0.3, 0.0], [0.4, 0.3, 0.0]])
    choices = np.asarray([[1, 4, 4], [1, 4, 4], [2, 2, 4]], dtype=np.int8)
    probability = np.asarray([0.9, 0.9, 0.1])
    recipe = AbstentionRecipe(2, 0.2, 0.5)
    selected, switched = apply_abstention_recipe(
        risks, choices, probability, fallback_action=2, recipe=recipe)
    np.testing.assert_array_equal(selected, np.asarray([1, 4, 2]))
    np.testing.assert_array_equal(switched, np.asarray([True, True, False]))


def test_cross_fit_selection_prefers_safe_recipe_on_harmful_switches() -> None:
    risks = np.asarray([[0.0, 0.2, 0.3], [0.0, 0.2, 0.3]])
    choices = np.asarray([[1, 1], [1, 1], [1, 1]], dtype=np.int8)
    targets = np.asarray([[1.0, 0.0, 2.0], [1.0, 0.0, 2.0]])
    record = CrossFitRecord(1, risks, choices, targets, np.ones(2))
    loose = AbstentionRecipe(2, 0.0, 0.0)
    strict = AbstentionRecipe(3, 2.0, 0.5)
    chosen, report = select_cross_fitted_recipe([record], 2, (loose, strict))
    assert chosen == strict
    assert report["switch_fraction"] == 0.0


def test_runner_dry_run_is_write_free() -> None:
    config = _config()
    output = ROOT / config["output_json"]
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, str(RUNNER), "--config", str(CONFIG)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] and not payload["scientific_run"] and not payload["writes_output"]
    assert payload["outer_cross_fitted_recipe_selection"]
    assert payload["candidate_recipes"] == 30
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after

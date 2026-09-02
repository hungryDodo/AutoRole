from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from autorole.train.daphnet_patient_local_residual_risk import (
    ResidualRecipe,
    apply_residual_recipe,
    contiguous_segment_folds,
    embargoed_training_mask,
    fit_ridge_residual,
    predict_ridge_residual,
    residual_recipe_grid,
    validate_patient_residual_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_patient_local_residual_risk.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_patient_local_residual_risk.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_freezes_patient_local_residual_and_prior_evidence() -> None:
    config = validate_patient_residual_config(_config())
    assert len(residual_recipe_grid(config)) == 48
    assert config["patient_residual"]["blocked_folds"] == 3
    assert config["reference"]["primary"] == (
        "calibration_best_whole_arm_across_complete_and_fixed_remainder")
    for binding in config["prior_evidence"].values():
        assert hashlib.sha256((ROOT / binding["path"]).read_bytes()).hexdigest() == binding["sha256"]


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("data", "evaluation_subjects", [1], "evaluation roster"),
        ("data", "block_epochs", 2, "timing"),
        ("shared_model", "seeds", [1], "shared model"),
        ("patient_residual", "ridge", [1.0], "grid"),
        ("reference", "primary", "complete_only", "reference"),
        ("gate", "minimum_subject_wins", 3, "gate"),
    ],
)
def test_config_rejects_post_design_mutation(section, field, value, match) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_patient_residual_config(config)


def test_contiguous_folds_and_embargo_preserve_segments() -> None:
    blocks = SimpleNamespace(segment_ids=np.asarray([10] * 6 + [20] * 6))
    indices = np.arange(12)
    folds = contiguous_segment_folds(indices, blocks, 3)
    np.testing.assert_array_equal(folds, [0, 0, 1, 1, 2, 2] * 2)
    mask = embargoed_training_mask(folds, blocks.segment_ids, validation_fold=1, embargo=1)
    np.testing.assert_array_equal(np.flatnonzero(mask), [0, 5, 6, 11])
    with pytest.raises(ValueError, match="too short"):
        contiguous_segment_folds(np.asarray([0, 1]), blocks, 3)


def test_ridge_residual_recovers_a_small_linear_patient_correction() -> None:
    x = np.asarray([
        [-2.0, 0.0], [-1.0, 1.0], [0.0, -1.0], [1.0, 0.5], [2.0, -0.5], [3.0, 1.0],
    ])
    coefficients = np.asarray([[0.5, -0.2, 0.1], [1.0, 0.5, -1.0], [-0.5, 1.0, 0.25]])
    y = np.concatenate((np.ones((len(x), 1)), x), axis=1) @ coefficients
    model = fit_ridge_residual(x, y, ridge=1e-8)
    np.testing.assert_allclose(predict_ridge_residual(model, x), y, atol=1e-7)
    with pytest.raises(ValueError, match="fit arrays"):
        fit_ridge_residual(x[:1], y[:1], ridge=1.0)


def test_residual_policy_abstains_by_normalized_advantage() -> None:
    shared = np.asarray([[0.4, 0.3, 0.8], [0.4, 0.3, 0.8]])
    residual = np.asarray([[0.0, -0.3, 0.0], [0.0, -0.02, 0.0]])
    selected, switched, risks = apply_residual_recipe(
        shared,
        residual,
        np.asarray([1, 1], dtype=np.int8),
        margin_scale=0.5,
        recipe=ResidualRecipe(ridge=1.0, patient_weight=1.0, normalized_margin=0.25),
    )
    np.testing.assert_array_equal(selected, [2, 1])
    np.testing.assert_array_equal(switched, [True, False])
    assert risks.shape == (2, 3)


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
    assert payload["candidate_recipes"] == 48
    assert payload["blocked_calibration_folds"] == 3
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after

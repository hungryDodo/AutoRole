from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.train.daphnet_patient_calibrated_selective_adapter import (
    PatientCalibrationRecipe,
    apply_patient_recipe,
    calibration_statistics,
    compatible_fallback_actions,
    patient_recipe_grid,
    validate_patient_adapter_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_patient_calibrated_selective_adapter.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_patient_calibrated_selective_adapter.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_freezes_disjoint_patient_calibration_and_strong_reference() -> None:
    config = validate_patient_adapter_config(_config())
    assert len(patient_recipe_grid(config)) == 32
    assert config["data"]["evaluation_subjects"] == [1, 2, 3, 5, 6]
    assert config["reference"]["primary"] == (
        "calibration_best_whole_arm_across_complete_and_fixed_remainder")
    assert not config["scientific_boundary"]["network_admission_eligible"]
    for binding in config["prior_evidence"].values():
        assert hashlib.sha256((ROOT / binding["path"]).read_bytes()).hexdigest() == binding["sha256"]


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("data", "evaluation_subjects", [1], "evaluation roster"),
        ("data", "block_epochs", 2, "timing"),
        ("direct_model", "seeds", [1], "model budget"),
        ("patient_calibration", "dynamic_shrinkage", [1.0], "calibration grid"),
        ("reference", "primary", "complete_only", "reference"),
        ("gate", "minimum_subject_wins", 3, "gate"),
    ],
)
def test_config_rejects_post_design_mutation(section, field, value, match) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_patient_adapter_config(config)


def test_patient_calibration_uses_only_supplied_calibration_arrays() -> None:
    seed_risks = np.asarray([
        [[0.4, 0.1, 0.7], [0.5, 0.2, 0.6]],
        [[0.3, 0.2, 0.8], [0.4, 0.1, 0.7]],
        [[0.5, 0.1, 0.6], [0.6, 0.2, 0.5]],
    ])
    targets = np.asarray([[0.5, 0.1, 0.8], [0.4, 0.2, 0.7]])
    target_center, prediction_center, scale = calibration_statistics(seed_risks, targets)
    np.testing.assert_allclose(target_center, [0.45, 0.15, 0.75])
    assert prediction_center.shape == (3, 3)
    assert scale == pytest.approx(0.6)
    with pytest.raises(ValueError, match="calibration arrays"):
        calibration_statistics(seed_risks[:, :, :2], targets)


def test_recipe_switches_only_with_patient_margin_and_seed_agreement() -> None:
    seed_risks = np.asarray([
        [[0.6, 0.1, 0.8], [0.30, 0.29, 0.8]],
        [[0.5, 0.2, 0.8], [0.31, 0.28, 0.8]],
        [[0.7, 0.1, 0.8], [0.29, 0.30, 0.8]],
    ])
    selected, switched, _, seed_choices = apply_patient_recipe(
        seed_risks,
        target_center=np.zeros(3),
        prediction_center=np.zeros((3, 3)),
        fallback_actions=np.asarray([1, 1], dtype=np.int8),
        margin_scale=0.5,
        recipe=PatientCalibrationRecipe(1.0, 3, 0.1),
    )
    np.testing.assert_array_equal(selected, [2, 1])
    np.testing.assert_array_equal(switched, [True, False])
    assert np.all(seed_choices[:, 0] == 2)


def test_zero_dynamic_shrinkage_is_patient_site_calibration_not_future_access() -> None:
    later_seed_risks = np.full((3, 4, 3), 100.0)
    selected, switched, ensemble, _ = apply_patient_recipe(
        later_seed_risks,
        target_center=np.asarray([0.4, 0.1, 0.6]),
        prediction_center=np.full((3, 3), -100.0),
        fallback_actions=np.asarray([1, 1, 2, 2], dtype=np.int8),
        margin_scale=0.2,
        recipe=PatientCalibrationRecipe(0.0, 3, 0.0),
    )
    np.testing.assert_allclose(ensemble, np.tile([0.4, 0.1, 0.6], (4, 1)))
    np.testing.assert_array_equal(selected, [2, 2, 2, 2])
    np.testing.assert_array_equal(switched, [True, True, False, False])


def test_compatible_fallback_requires_exact_prefix_and_constant_remainder() -> None:
    schedule = np.asarray([1, 2, 2, 2, 1, 4, 4, 4], dtype=np.int8)
    np.testing.assert_array_equal(compatible_fallback_actions(schedule, 1), [2, 4])
    with pytest.raises(ValueError, match="compatible fallback"):
        compatible_fallback_actions(np.asarray([2, 2, 2, 2], dtype=np.int8), 1)
    with pytest.raises(ValueError, match="compatible fallback"):
        compatible_fallback_actions(np.asarray([1, 2, 4, 2], dtype=np.int8), 1)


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
    assert payload["candidate_recipes"] == 32
    assert payload["task_admission_pending_result"]
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after

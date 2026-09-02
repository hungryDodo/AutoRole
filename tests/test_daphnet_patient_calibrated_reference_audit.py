from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.train.daphnet_patient_calibrated_reference_audit import (
    fixed_remainder_epoch_actions,
    validate_patient_reference_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_patient_calibrated_reference_audit.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_patient_calibrated_reference_audit.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_freezes_stronger_patient_reference_family() -> None:
    config = validate_patient_reference_config(_config())
    assert config["reference_family"]["primary"] == (
        "calibration_best_whole_arm_across_complete_and_fixed_remainder")
    assert config["data"]["evaluation_subjects"] == [1, 2, 3, 5, 6]
    assert not config["scientific_boundary"]["admission_eligible"]


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("data", "evaluation_subjects", [1], "evaluation roster"),
        ("data", "expected_event_bearing_evaluation_subjects", [1], "event roster"),
        ("data", "block_epochs", 2, "timing"),
        ("reference_family", "primary", "complete_only", "family"),
        ("opportunity_oracle", "paid_prefix_epochs", 2, "oracle"),
        ("gate", "minimum_subject_wins", 3, "gate"),
    ],
)
def test_config_rejects_post_design_mutation(section, field, value, match) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_patient_reference_config(config)


def test_fixed_remainder_actions_keep_exact_prefix_and_work() -> None:
    actions = fixed_remainder_epoch_actions(1, 4, 3)
    np.testing.assert_array_equal(
        actions, np.asarray([1, 4, 4, 4, 1, 4, 4, 4, 1, 4, 4, 4], dtype=np.int8))
    with pytest.raises(ValueError, match="invalid"):
        fixed_remainder_epoch_actions(3, 4, 3)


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
    assert payload["strong_reference_includes_fixed_remainder"]
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after

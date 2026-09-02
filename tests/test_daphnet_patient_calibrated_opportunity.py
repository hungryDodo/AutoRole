from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.train.daphnet_patient_calibrated_opportunity import (
    recording_split,
    validate_patient_calibration_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_patient_calibrated_opportunity.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_patient_calibrated_opportunity.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_freezes_disjoint_patient_calibration_roster() -> None:
    config = validate_patient_calibration_config(_config())
    assert config["data"]["evaluation_subjects"] == [1, 2, 3, 5, 6]
    assert config["data"]["expected_event_bearing_evaluation_subjects"] == [1, 2, 3, 5]
    assert config["calibration_protocol"]["no_cross_recording_state"]
    assert not config["scientific_boundary"]["admission_eligible"]


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("data", "evaluation_subjects", [1], "evaluation roster"),
        ("data", "expected_event_bearing_evaluation_subjects", [1], "event roster"),
        ("data", "block_epochs", 2, "timing"),
        ("calibration_protocol", "calibration_recording", "latest", "protocol"),
        ("opportunity_oracle", "paid_prefix_epochs", 2, "oracle"),
        ("gate", "minimum_subject_wins", 3, "gate"),
    ],
)
def test_config_rejects_post_design_mutation(section, field, value, match) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_patient_calibration_config(config)


def test_recording_split_uses_earliest_then_strictly_later_recordings() -> None:
    class Blocks:
        subjects = np.asarray([1, 1, 1, 1, 2])
        epoch_indices = np.asarray([[0], [1], [2], [3], [4]])

    class Epochs:
        recording_ids = np.asarray([101, 101, 102, 103, 201])

    calibration, evaluation, calibration_blocks, evaluation_blocks = recording_split(
        1, Epochs(), Blocks())
    assert calibration == 101 and evaluation == (102, 103)
    np.testing.assert_array_equal(calibration_blocks, np.asarray([0, 1]))
    np.testing.assert_array_equal(evaluation_blocks, np.asarray([2, 3]))
    with pytest.raises(ValueError, match="no later recording"):
        recording_split(2, Epochs(), Blocks())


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
    assert payload["event_bearing_subjects"] == [1, 2, 3, 5]
    assert payload["no_event_subjects"] == [6]
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after

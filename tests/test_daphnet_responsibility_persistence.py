from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.train.daphnet_responsibility_persistence import (
    previous_best_schedule,
    responsibility_transition_summary,
    validate_responsibility_persistence_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_responsibility_persistence.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_responsibility_persistence.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_freezes_previous_best_privileged_boundary() -> None:
    config = validate_responsibility_persistence_config(_config())
    assert config["responsibility"]["single_site_actions"] == [1, 2, 4]
    assert config["scientific_boundary"]["previous_counterfactual_losses_used"]
    assert not config["scientific_boundary"]["admission_eligible"]


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("data", "opened_subjects", [1], "roster"),
        ("data", "block_epochs", 2, "timing"),
        ("responsibility", "subsequent_action", "current_best", "action rule"),
        ("gate", "minimum_subject_wins", 4, "gate"),
    ],
)
def test_config_rejects_post_design_mutation(section, field, value, match) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_responsibility_persistence_config(config)


def test_previous_best_resets_at_every_segment() -> None:
    current = np.asarray([1, 2, 4, 4, 2, 1], dtype=np.int8)
    segments = np.asarray([10, 10, 10, 20, 20, 30], dtype=np.int64)
    schedule = previous_best_schedule(current, segments, initial_action=4)
    np.testing.assert_array_equal(schedule, np.asarray([4, 1, 2, 4, 4, 4]))


def test_transition_summary_excludes_segment_boundaries() -> None:
    actions = np.asarray([1, 1, 2, 4, 4, 4], dtype=np.int8)
    segments = np.asarray([1, 1, 1, 2, 2, 2], dtype=np.int64)
    summary = responsibility_transition_summary(actions, segments)
    assert summary["transitions"] == 4
    assert summary["transition_counts"] == [[1, 1, 0], [0, 0, 0], [0, 0, 2]]
    assert summary["self_transition_fraction"] == 0.75
    assert summary["mean_run_blocks"] == 2.0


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
    assert payload["previous_counterfactual_losses_used"]
    assert not payload["current_values_labels_or_losses_used_at_decision"]
    assert not payload["admission_eligible"]
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after

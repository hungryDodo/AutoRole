from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.train.daphnet_within_block_prefix import (
    build_prefix_oracle_epoch_actions,
    validate_within_block_prefix_config,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/daphnet_within_block_prefix_opportunity.yaml"
RUNNER = ROOT / "scripts/data/run_daphnet_within_block_prefix.py"


def _config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_freezes_paid_prefix_and_illegal_remainder_boundary() -> None:
    config = validate_within_block_prefix_config(_config())
    assert config["prefix_protocol"]["paid_prefix_epochs"] == 1
    assert config["prefix_protocol"]["assigned_remainder_epochs"] == 3
    assert config["scientific_boundary"]["current_remainder_labels_and_counterfactual_losses_used"]
    assert not config["scientific_boundary"]["admission_eligible"]


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("data", "opened_subjects", [1], "roster"),
        ("data", "block_epochs", 2, "timing"),
        ("prefix_protocol", "paid_prefix_epochs", 2, "protocol"),
        ("gate", "minimum_subject_wins", 4, "gate"),
    ],
)
def test_config_rejects_post_design_mutation(section, field, value, match) -> None:
    config = deepcopy(_config())
    config[section][field] = value
    with pytest.raises(ValueError, match=match):
        validate_within_block_prefix_config(config)


def test_prefix_oracle_pays_first_epoch_and_holds_remainder_site() -> None:
    losses = np.asarray([
        [1.0, 4.0, 2.0],
        [5.0, 3.0, 1.0],
    ])
    epoch_actions, remainder = build_prefix_oracle_epoch_actions(losses, prefix_action=2)
    np.testing.assert_array_equal(remainder, np.asarray([1, 4]))
    np.testing.assert_array_equal(epoch_actions, np.asarray([2, 1, 1, 1, 2, 4, 4, 4]))


def test_prefix_oracle_rejects_non_site_prefix() -> None:
    with pytest.raises(ValueError, match="not single-site"):
        build_prefix_oracle_epoch_actions(np.zeros((2, 3)), prefix_action=3)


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
    assert payload["paid_prefix_epochs"] == 1 and payload["assigned_remainder_epochs"] == 3
    assert payload["current_remainder_labels_used"] and not payload["admission_eligible"]
    assert payload["reserved_subjects_opened"] == []
    after = output.read_bytes() if output.exists() else None
    assert before == after
